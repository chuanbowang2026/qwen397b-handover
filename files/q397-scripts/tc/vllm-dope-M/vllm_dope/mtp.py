"""MTP 投机解码（`speculative_config={"method": "mtp", ...}`，V2 的 `MTPSpeculator`）在本平台上的几处接线：起草器就是目标检查点里自带的
MTP 层（Qwen3.5 的 `mtp.*`：一层门控全注意力 + MoE 解码层、fc、三个 norm），与目标共用词嵌入与 lm_head。

运行器构造时（`install`）在起草器实例上包四层，装完目标之后（`finish_load`）再接一处：

1. **装载**：词嵌入与 lm_head 构造时建在 meta 上（`drafter_tables.tables_on_meta`：vLLM 装完就换成目标的，先在设备上分一份 2 GB 的表再放掉会在
   池区里夹出洞、整模型上也放不下）；MTP 的装载函数只认 `mtp.*`（检查点里的 embed_tokens、lm_head 不装进 meta 上的表）；切了族时按层次序读检查点的
   迭代器只交 `mtp.*`（`layer_order_load.only_prefixes`：不再把目标 400 GB 的张量读一遍才丢掉）。
2. **整图只录起草前向**（同 DFlash 的 `drafter_graph_query_only` 的做法）：录图期间起草第 0 步（`_prefill`）与第 1 步起（`_generate_draft`）
   都换成只跑 `_run_model`（MTP 层前向加末层 norm），按（段，token 数）留下录图那一次的输出；重放之后在图外照上游的 `_prefill` / `_generate_draft`
   取词、写回草稿、推进输入（`_run_model` 临时换成交回留下的输出）。取行、写回在图外（替身与按下标取行落主机）。
3. **词嵌入留在主机**（选项 `embed_table="host"`，目标的表在主机上）：起草器的词嵌入层换成「交回常驻缓冲的前 n 行」的小层（不发射），
   `_run_model` 之前（录图时不做、重放之前补做）在图外读回这一步的 token、主机上取行、拷进缓冲（`HostEmbeddings`，与目标同一张表）。
4. **贪心取词在设备上**（`device_argmax_for_drafts`，同 DFlash）。
5. **板内张量并行**（`finish_load`）：起草器按主干同样的族切（attn、o_proj、mlp、moe 与路由门；lm_head 是目标那一个、已经切过），
   q、k 的 norm 并发射与 gate_up 带 silu 照目标的做法连上，装完把只在 chip0 有效的权重广播到各颗。MTP 的 fc（`[2H → H]`，BF16 64 MB）不切、每颗一份。

验证一步（目标前向 γ+1 行）与接受规则照 n-gram / DFlash 那一套（`vllm_dope.speculative`）；GDN 的状态按 1 + γ 个槽存（`vllm_dope.layers.gdn`）。
"""

from __future__ import annotations

import functools
import inspect
from typing import Any

import numpy as np
import torch
from vllm.logger import init_logger

from vllm_dope.errors import NotSupportedOnDope, StandInInvariant

__all__ = ["finish_load", "install"]

logger = init_logger(__name__)

#: MTP 层在检查点里的名字前缀。
PREFIX = "mtp."

#: 上游名字（升版改了在这里点名拒）。
NEEDS = ("load_model", "capture", "propose", "_run_model", "_prefill", "_generate_draft", "sample_draft")


def install(speculator: Any, runner: Any) -> dict[str, int]:
    """运行器构造时调（见模块文档 1–4）。回计数（挂在起草器上 `dope_graph`）。"""
    missing = [name for name in NEEDS if not callable(getattr(speculator, name, None))]
    if missing:
        raise StandInInvariant(
            f"{type(speculator).__name__} 没有 {missing}：MTP 的接线照着 vLLM 的 TargetDependentARSpeculator 写，要跟着它改"
        )
    _wrap_load(speculator)

    def per_step_metadata() -> None:
        # 第 1 步起每一步单独录一张图、每步之间在图外取词（只录起草前向的前提）：不走上游「一张图里录完几步、步间就地更新元数据」那条
        speculator.supports_decode_metadata_update = False

    speculator._configure_decode_metadata_update = per_step_metadata
    counts = _graph_forward_only(speculator)
    from vllm_dope.runner.model_runner import device_argmax_for_drafts

    device_argmax_for_drafts(speculator)
    return counts


# ─── 1. 装载 ───


def _wrap_load(speculator: Any) -> None:
    from vllm.model_executor.models import qwen3_5_mtp

    from vllm_dope import layer_order_load
    from vllm_dope.runner import drafter_tables

    load = speculator.load_model

    @functools.wraps(load)
    def loading(*args: Any, **kwargs: Any) -> Any:
        cls = qwen3_5_mtp.Qwen3_5MTP
        original = cls.is_unused_checkpoint_weight
        cls.is_unused_checkpoint_weight = lambda self, name: not name.startswith(PREFIX)  # type: ignore[method-assign]
        try:
            with drafter_tables.tables_on_meta(embed=True, head=True), layer_order_load.only_prefixes((PREFIX,)):
                result = load(*args, **kwargs)
        finally:
            cls.is_unused_checkpoint_weight = original  # type: ignore[method-assign]
        model = getattr(speculator, "model", None)
        left = [] if model is None else [name for name, param in model.named_parameters() if param.is_meta]
        if left:
            raise NotSupportedOnDope(
                f"MTP 起草器装完还有 meta 上的参数 {left}：本平台按「与目标共用词嵌入、lm_head」没在设备上分，上游却没换成目标的"
            )
        logger.info("vllm-dope：MTP 起草器装好（只读 mtp.*，词嵌入与 lm_head 与目标共用）")
        return result

    speculator.load_model = loading


# ─── 2/3. 整图只录起草前向；词嵌入留主机时图外取行 ───


class _BufferRows(torch.nn.Module):
    """起草器的词嵌入层（目标的表在主机上时）：交回常驻缓冲的前 n 行（视图，不发射）；缓冲由 `_run_model` 之前在图外填好。"""

    def __init__(self, buffer: torch.Tensor) -> None:
        super().__init__()
        self.buffer = buffer

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.buffer[: int(input_ids.shape[0])]


def _graph_forward_only(speculator: Any) -> dict[str, int]:
    outputs: dict[tuple[str, int], Any] = {}
    picked: dict[tuple[str, int], Any] = {}
    step: dict[str, Any] = {"num_reqs": 0, "embeds": None, "tokens": None}
    counts = {"captured": 0, "replays": 0}
    capture, propose, run_model = speculator.capture, speculator.propose, speculator._run_model

    def fill(num_tokens: int, host_ids: Any = None) -> None:
        """词嵌入留主机时：这一步前 `num_tokens` 个 token 的行取进常驻缓冲（`host_ids` 给了就用主机上已知的 token，不读回）。"""
        embeds = step["embeds"]
        if embeds is None or not num_tokens:
            return
        if host_ids is None:
            embeds.prepare(speculator.input_buffers.input_ids, num_tokens, num_tokens)
            return
        embeds.buffer[:num_tokens].copy_(
            embeds.layer(torch.from_numpy(np.asarray(host_ids[:num_tokens], dtype=np.int64)))
        )

    @functools.wraps(run_model)
    def running(num_tokens: int, *args: Any, **kwargs: Any) -> Any:
        if not torch.cuda.is_current_stream_capturing():
            fill(int(num_tokens))
        return run_model(num_tokens, *args, **kwargs)

    def forward_only(phase: str) -> Any:
        def run(
            num_reqs: int,
            num_tokens: int,
            attn_metadata: Any,
            slot_mappings: Any,
            num_tokens_across_dp: Any,
            cudagraph_runtime_mode: Any = None,
            *rest: Any,
            **kwargs: Any,
        ) -> None:
            result = speculator._run_model(
                num_tokens, attn_metadata, slot_mappings, num_tokens_across_dp, cudagraph_runtime_mode
            )
            tokens = _graph_tail(speculator, phase, int(num_reqs), int(num_tokens), result)
            if torch.cuda.is_current_stream_capturing():  # 预热那几遍不算：留录图那一次的输出（重放写回的就是它）
                outputs[(phase, int(num_tokens))] = result
                picked[(phase, int(num_tokens))] = tokens

        return run

    def wrap_replay(manager: Any, phase: str) -> None:
        if manager is None or getattr(manager.run_fullgraph, "_vllm_dope_mtp", False):
            return
        replay = manager.run_fullgraph

        def replaying(desc: Any) -> Any:
            fill(int(desc.num_tokens))
            result = replay(desc)
            hidden = outputs.get((phase, int(desc.num_tokens)))
            if hidden is None:
                raise StandInInvariant(f"MTP 起草器重放的档位（{phase}，{desc.num_tokens}）录图时没有留下前向的输出")
            speculator._run_model = lambda *args, **kwargs: hidden
            try:
                if phase == "prefill":
                    type(speculator)._prefill(speculator, step["num_reqs"], int(desc.num_tokens), None, None, None)
                else:
                    type(speculator)._generate_draft(
                        speculator,
                        step["num_reqs"],
                        int(desc.num_tokens),
                        None,
                        None,
                        None,
                        None,
                        int(
                            step["tokens"]
                            or getattr(desc, "num_speculative_tokens", 0)
                            or speculator.num_speculative_steps
                        ),
                    )
            finally:
                speculator._run_model = running
            counts["replays"] += 1
            return result

        replaying._vllm_dope_mtp = True  # type: ignore[attr-defined]
        replaying._vllm_dope_replay = replay  # type: ignore[attr-defined]
        manager.run_fullgraph = replaying

    @functools.wraps(capture)
    def capturing(*args: Any, **kwargs: Any) -> Any:
        outputs.clear()
        picked.clear()
        speculator._prefill = forward_only("prefill")
        speculator._generate_draft = forward_only("decode")
        try:
            return capture(*args, **kwargs)
        finally:
            del speculator._prefill
            del speculator._generate_draft
            wrap_replay(speculator.prefill_cudagraph_manager, "prefill")
            wrap_replay(speculator.decode_cudagraph_manager, "decode")
            counts["captured"] = len(outputs)

    perturb = _perturb_every()
    oracle = _oracle_token()

    fast = _FastPath(speculator, picked, outputs, fill, counts)
    signature = inspect.signature(propose)

    @functools.wraps(propose)
    def proposing(input_batch: Any, *args: Any, **kwargs: Any) -> Any:
        step["num_reqs"] = int(input_batch.num_reqs)
        step["tokens"] = kwargs.get("num_speculative_tokens")
        bound = signature.bind(input_batch, *args, **kwargs)
        drafts = fast.propose(bound.arguments)
        if drafts is None:
            drafts = propose(input_batch, *args, **kwargs)
            counts["slow"] = counts.get("slow", 0) + 1
        else:
            counts["fast"] = counts.get("fast", 0) + 1
        total = counts.get("fast", 0) + counts.get("slow", 0)
        if total & (total - 1) == 0:  # 第 1、2、4、8……次记一行
            logger.info(
                "vllm-dope：MTP 起草 %d 次：快路 %d、上游 %d", total, counts.get("fast", 0), counts.get("slow", 0)
            )
        if not kwargs.get("dummy_run", False):
            if oracle is not None:
                from vllm_dope.standins._common import upload_all

                upload_all([(drafts, np.full(tuple(drafts.shape), oracle, dtype=np.int64))])
            if perturb:
                _perturb(drafts, step, perturb)
        return drafts

    def forget() -> None:
        outputs.clear()
        picked.clear()
        counts["captured"] = 0

    def use_host_embeddings(embeds: Any) -> None:
        step["embeds"] = embeds

    speculator._run_model = running
    speculator.capture = capturing
    speculator.propose = proposing
    speculator.dope_graph = counts
    speculator.dope_graph_forget = forget
    speculator.dope_use_host_embeddings = use_host_embeddings
    return counts


#: 调试：起草的第几步故意改错（环境变量 `VLLM_DOPE_MTP_PERTURB=n`：每 n 次起草改一列，轮着改第 0..γ 列，第 γ 列是「不改」），
#: 让验证步在不同位置拒收——贪心下输出照样要与不开 MTP 逐位相同（回滚的那几条路都走到）。缺省 0 不改。
PERTURB_ENV = "VLLM_DOPE_MTP_PERTURB"


def _graph_tail(speculator: Any, phase: str, num_reqs: int, num_tokens: int, result: Any) -> Any:
    """录进起草图里的收尾：对每一行算 lm_head、取 argmax（设备上的 kernel），交回 `[行数]` 的 token；第 1 步起（`decode`）
    再把这一步的隐状态拷进下一步的输入隐状态（`speculator.hidden_states` 的前几行）。贪心起草只用得着 argmax，logits 不读回主机。"""
    from vllm_dope.layers import draft_argmax

    last, hidden = result if isinstance(result, tuple) else (result, result)
    rows = num_tokens if phase == "prefill" else num_reqs
    logits = speculator.compute_draft_logits(last[:rows], 0)
    tokens = draft_argmax.argmax_rows(logits)
    if phase == "decode":
        speculator.hidden_states[:rows].copy_(hidden[:rows])
    return tokens


class _FastPath:
    """贪心、整批都在验证（每条请求 γ+1 个 token）、起草图都录了时的起草（替代上游 `propose`，见模块文档「快路」）：

    1. 主机上算起草第 0 步的输入：第 i 行的 token 是目标第 i + 1 个输入（被接受的草稿），最后一个被接受的位置放这一步采到的 token；位置照目标；
       隐状态拷目标末层的整段（设备上一次拷贝）。读回三样（这一步采到几个、采到的 token、目标的输入 token）；
    2. 重放起草第 0 步的图（MTP 前向 + 全部行的 lm_head 与 argmax），读回各行的 token，取每条请求最后一个被接受的那一行当第 0 个草稿；
       那一行的隐状态拷进下一步的输入；
    3. 第 1..γ−1 步：位置、序列长、请求边界、token 在主机上算好上传，按上游同样的写法建槽位映射与注意力元数据，重放第 1 步起的图
       （前向 + lm_head + argmax + 隐状态拷回），读回 token。
    草稿写进 `draft_tokens` 交回。条件不满足（有预填、批不齐、随机起草、档位没录、调试开关）交回 None，照上游走。"""

    def __init__(
        self,
        speculator: Any,
        picked: dict[tuple[str, int], Any],
        outputs: dict[tuple[str, int], Any],
        fill: Any,
        counts: dict[str, int],
    ) -> None:
        self.spec = speculator
        self.picked = picked
        self.outputs = outputs
        self.fill = fill
        self.counts = counts

    def propose(self, args: dict[str, Any]) -> Any:
        import os

        spec = self.spec
        if os.environ.get("VLLM_DOPE_MTP_FAST", "1") == "0" or args.get("dummy_run") or args.get("is_profile"):
            return None
        batch = args["input_batch"]
        k = args.get("num_speculative_tokens")
        k = spec.num_speculative_steps if k is None else int(k)
        reqs = int(batch.num_reqs)
        if k != spec.num_speculative_steps or k < 1 or reqs == 0 or getattr(spec, "draft_logits", None) is not None:
            return None
        if getattr(spec, "use_local_argmax_reduction", False) or getattr(spec, "pcp_manager", None) is not None:
            return None
        if args.get("aux_hidden_states") or args.get("mm_inputs") or args.get("dp_sync_state") is not None:
            return None
        width = k + 1
        tokens = int(batch.num_tokens)
        qsl = np.asarray(batch.query_start_loc_np[: reqs + 1], dtype=np.int64)
        if tokens != reqs * width or not np.array_equal(np.diff(qsl), np.full(reqs, width)) or batch.has_prefill:
            return None
        if ("prefill", tokens) not in self.picked or (k > 1 and ("decode", reqs) not in self.picked):
            return None
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp

        desc_p, _ = dispatch_cg_and_sync_dp(
            spec.prefill_cudagraph_manager, reqs, tokens, width, dp_size=spec.dp_size, dp_rank=spec.dp_rank
        )
        if desc_p.cg_mode != CUDAGraphMode.FULL or int(desc_p.num_tokens) != tokens:
            return None
        desc_d = None
        if k > 1:
            desc_d, _ = dispatch_cg_and_sync_dp(
                spec.decode_cudagraph_manager, reqs, reqs, 1, dp_size=spec.dp_size, dp_rank=spec.dp_rank
            )
            if desc_d.cg_mode != CUDAGraphMode.FULL or int(desc_d.num_tokens) != reqs:
                return None
        return self._run(batch, args, reqs, k, qsl, desc_p, desc_d)

    def _run(self, batch: Any, args: dict[str, Any], reqs: int, k: int, qsl: Any, desc_p: Any, desc_d: Any) -> Any:
        from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer

        from vllm_dope.standins._common import upload_all
        from vllm_dope.standins._host import host_read

        spec = self.spec
        width = k + 1
        tokens = reqs * width
        buffers = spec.input_buffers
        # 1. 起草第 0 步的输入
        sampled = host_read(args["num_sampled"][:reqs], "mtp.num_sampled").astype(np.int64)
        idx = np.asarray(batch.idx_mapping_np[:reqs], dtype=np.int64)
        bonus = host_read(args["last_sampled"], "mtp.last_sampled").astype(np.int64).reshape(-1)[idx]
        target_ids = host_read(batch.input_ids[:tokens], "mtp.target_input_ids").astype(np.int64)
        computed = np.asarray(batch.num_computed_tokens_np[:reqs], dtype=np.int64)
        ids = target_ids.copy()
        pos = np.zeros(tokens, dtype=np.int64)
        last = np.zeros(reqs, dtype=np.int64)
        for r in range(reqs):
            start, accepted = int(qsl[r]), int(sampled[r])
            if not 1 <= accepted <= width:
                return None  # 不该出现：交回上游
            ids[start : start + accepted - 1] = target_ids[start + 1 : start + accepted]
            ids[start + accepted - 1] = bonus[r]
            pos[start : start + width] = computed[r] + np.arange(width)
            last[r] = start + accepted - 1
        spec.draft_max_seq_len = min(int(batch.seq_lens_cpu_upper_bound[:reqs].max()) + k, spec.max_model_len)
        upload_all([(buffers.input_ids[:tokens], ids), (buffers.positions[:tokens], pos)])
        spec.hidden_states[:tokens].copy_(args["last_hidden_states"][:tokens])
        spec.idx_mapping[:reqs].copy_(batch.idx_mapping[:reqs])
        self.fill(tokens, ids)
        # 2. 起草第 0 步（重放原来的图：不经上游取词那一层包装）
        self._replay(spec.prefill_cudagraph_manager, desc_p)
        rows = host_read(self.picked[("prefill", tokens)][:tokens], "mtp.draft_tokens").astype(np.int64)
        drafts = np.zeros((reqs, k), dtype=np.int64)
        drafts[:, 0] = rows[last]
        if k > 1:
            last_hidden, _hidden = self._unpack(self.outputs[("prefill", tokens)])
            for r in range(reqs):
                spec.hidden_states[r : r + 1].copy_(last_hidden[int(last[r]) : int(last[r]) + 1])
            seq_upper = batch.seq_lens_cpu_upper_bound
            max_reqs = int(spec.max_num_reqs)
            qsl_d = np.minimum(np.arange(max_reqs + 1), reqs)
            seq = np.zeros(max_reqs, dtype=np.int64)
            for step in range(1, k):
                position = computed + sampled - 1 + step
                seq[:reqs] = np.minimum(position + 1, spec.max_model_len)
                upload_all(
                    [
                        (buffers.input_ids[:reqs], drafts[:, step - 1]),
                        (buffers.positions[:reqs], np.minimum(position, spec.max_model_len - 1)),
                        (buffers.query_start_loc[: max_reqs + 1], qsl_d),
                        (buffers.seq_lens[:max_reqs], seq),
                    ]
                )
                slot_mappings = spec.block_tables.compute_slot_mappings(
                    spec.idx_mapping[:reqs],
                    buffers.query_start_loc[: reqs + 1],
                    buffers.positions[:reqs],
                    int(desc_d.num_tokens),
                )
                build_slot_mappings_by_layer(slot_mappings, spec.kv_cache_config)
                spec._build_uniform_attn_metadata(
                    num_reqs=reqs, batch_desc=desc_d, num_query_per_req=1, seq_lens_cpu_upper_bound=seq_upper, step=step
                )
                self.fill(reqs, drafts[:, step - 1])
                self._replay(spec.decode_cudagraph_manager, desc_d)
                drafts[:, step] = host_read(self.picked[("decode", reqs)][:reqs], "mtp.draft_tokens").astype(np.int64)
        out = spec.draft_tokens[:reqs]
        upload_all([(out, drafts)])
        return out

    @staticmethod
    def _replay(manager: Any, desc: Any) -> None:
        run = manager.run_fullgraph
        getattr(run, "_vllm_dope_replay", run)(desc)

    @staticmethod
    def _unpack(result: Any) -> tuple[Any, Any]:
        return result if isinstance(result, tuple) else (result, result)


#: 调试：草稿一律换成这个 token（环境变量 `VLLM_DOPE_MTP_ORACLE=t`）。假权重的目标贪心下常常一直出同一个 token，草稿换成它就全被接受，
#: 再配 `VLLM_DOPE_MTP_PERTURB` 在不同位置改错，接受数 1..γ+1 的各条回滚路都走到。缺省不换。
ORACLE_ENV = "VLLM_DOPE_MTP_ORACLE"


def _oracle_token() -> int | None:
    import os

    value = os.environ.get(ORACLE_ENV, "")
    return int(value) if value else None


def _perturb_every() -> int:
    import os

    return max(0, int(os.environ.get(PERTURB_ENV, "0") or 0))


def _perturb(drafts: Any, step: dict[str, Any], every: int) -> None:
    calls = step["perturb_calls"] = step.get("perturb_calls", 0) + 1
    if calls % every:
        return
    width = int(drafts.shape[1]) if drafts.dim() == 2 else 0
    column = (calls // every) % (width + 1)
    if column < width:  # 调试用：读回、主机上改、写回（设备上没有 i64 的加法）
        from vllm_dope.standins._common import upload_all
        from vllm_dope.standins._host import host_read

        values = host_read(drafts[:, column], "mtp.perturb").astype(np.int64) + 1
        upload_all([(drafts[:, column], values)])


# ─── 5. 装完目标之后 ───


def finish_load(runner: Any, options: Any) -> None:
    """装完目标（含张量并行切开）之后：起草器的词嵌入留主机时换成缓冲取行；板内张量并行时按主干的族切开起草器、连融合、广播权重。"""
    speculator = runner.speculator
    drafter = speculator.model
    inner = drafter.model
    embed = getattr(inner, "embed_tokens", None)
    if getattr(embed, "dope_host_table", False):
        from vllm_dope.runner.embed_table import HostEmbeddings

        embeds = HostEmbeddings(embed, max_num_tokens=int(runner.max_num_tokens), device=runner.device)
        inner.embed_tokens = _BufferRows(embeds.buffer)
        speculator.dope_use_host_embeddings(embeds)
        logger.info(
            "vllm-dope：MTP 起草器的词嵌入与目标共用主机上的表：图外取行进常驻缓冲（%d 字节）", embeds.buffer_bytes
        )
    from vllm_dope import gate_up_silu
    from vllm_dope.layers import qk_norm

    silu = gate_up_silu.link(drafter)
    qk = qk_norm.link(drafter)
    logger.info("vllm-dope：MTP 起草器 gate_up 带 silu：%s；q、k 的 norm 并发射：%s", silu.get("linked"), qk)
    if options.placement != "tp":
        return
    from vllm_dope import device, tensor_parallel

    split = tuple(family for family in options.tp_split if family != "lm_head")  # lm_head 是目标那一个，切过了
    dims = tensor_parallel.dims_of(runner.vllm_config)
    blocks = tensor_parallel.split_model(
        drafter,
        split,
        dims,
        head_to=tensor_parallel.head_exchange_to(options),
        chips=options.planning_chips(),
        expect={"mlp": 1, "attn": 1, "o_proj": 1},
    )
    weights, undefined = tensor_parallel.broadcast_weights(
        drafter, device_type=runner.device.type, segments=device.tp_segments, broadcast=device.tp_broadcast
    )
    if undefined:
        raise NotSupportedOnDope(f"MTP 起草器装完有没写过的权重 {undefined}")
    logger.info(
        "vllm-dope：MTP 起草器按 %s 切开（%d 块），装完广播了 %d 段、%d 字节",
        list(split),
        blocks,
        weights["broadcasts"],
        weights["broadcast_bytes"],
    )
