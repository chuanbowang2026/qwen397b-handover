"""板内张量并行时的贪心 argmax：每颗芯粒只对自己那段词表取（部分 argmax），交换到 chip0，主机上合并。

**为什么**：词表头（lm_head）按词表切开（`tensor_parallel` 的 `lm_head` 族），每颗算自己那几列 logits，再交换成整行；之后的 argmax
（`draft_argmax` 的 kernel）是复制发射——十六颗芯粒每颗都把整行 248 320 个 logits 扫一遍。397B 的 MTP 验证步 4 行约 5 ms、起草每行约 1.3 ms，
全是重复的活。这里每颗只扫自己那一段（约 1/16），写（下标、这一段的最大值、有没有 NaN）三样，交换到 chip0；读回的人（MTP 起草、验证）
本来就要把 token 读回主机，就在主机上把 16 段合并成整行的结果。

**与整行 argmax 逐个相同**（`torch.argmax` 的规矩，同 `draft_argmax`）：各段按列的次序排（芯粒号小的列在前）；有 NaN 的行取第一个有 NaN 的段的下标
（段内是第一个 NaN）；否则取最大值最早出现的段（段内是最早的那个下标；+0 与 −0 相等；+inf 同理；整行 −inf 取第 0 段的第一个、即 0）。

**用在哪**：MTP 验证整图里录的 argmax（`DopeModelRunner._ForwardWithLogits`）、MTP 起草图的取词（`vllm_dope.mtp._graph_tail`）。
不切 lm_head、行数超过 `draft_argmax.MAX_ROWS`、某一段的形态 kernel 不收时 `partial` 回 `None`，调用方照旧用整行的 kernel。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

__all__ = [
    "Partial",
    "combine",
    "common_chunk",
    "forget",
    "head_argmax",
    "head_of",
    "materialize",
    "partial",
    "read_tokens",
]


@dataclass
class Partial:
    """一次部分 argmax 的结果：`blocked` 是按芯粒分块的 f32 `[芯粒数, PROGRAMS·4H]`（交换到了 chip0），`rows` 行，`half` 是每个 program 的行数。"""

    blocked: torch.Tensor
    rows: int
    half: int
    chips: list[int]


def head_of(model: Any) -> Any:
    """模型的词表头（多模态外壳挂在 language_model 上）。"""
    head = getattr(model, "lm_head", None)
    if head is None:
        head = getattr(getattr(model, "language_model", None), "lm_head", None)
    return head


def _cuts(head: Any, vocab: int) -> list[tuple[int, int, int]] | None:
    """词表头切开时各颗的（芯粒号、起列、列数），列数截到词表之内；没切或不止一块回 `None`。"""
    from vllm_dope import prepack

    blocks = getattr(head, prepack.TP_BLOCKS, None)
    if not blocks or len(blocks) != 1:
        return None
    block = blocks[0]
    cuts = []
    for chip, (col0, n) in enumerate(zip(block.col0, block.n, strict=True)):
        n = max(0, min(int(n), vocab - int(col0)))
        if n:
            cuts.append((chip, int(col0), n))
    return cuts or None


def partial(logits: torch.Tensor, head: Any) -> Partial | None:
    """`logits` `[行, 词表]`（整行、各颗都有：词表头交换到了各颗）上的部分 argmax，见模块文档；做不了回 `None`。"""
    from vllm_dope import prepack
    from vllm_dope.layers import draft_argmax
    from vllm_dope.tensor_parallel import _columns, _exchange, _padded_chip_blocks, _paired, _record

    if logits.dim() != 2 or logits.device.type != "dope" or head is None:
        return None
    rows, vocab = (int(v) for v in logits.shape)
    if rows == 0 or rows > draft_argmax.MAX_ROWS or draft_argmax.refusal(logits) is not None:
        return None
    cuts = _cuts(head, vocab)
    if cuts is None or len(cuts) < 2:
        return None
    for _chip, col0, n in cuts:
        piece = logits[:, col0 : col0 + n]
        if draft_argmax.refusal(piece) is not None:
            return None
    chips = len(getattr(head, prepack.TP_BLOCKS)[0].n)
    half = draft_argmax.rows_per_program(rows)
    width = draft_argmax.PROGRAMS * 4 * half
    blocked = _padded_chip_blocks((chips, 1, 1, width), torch.empty(0, dtype=torch.float32, device=logits.device))
    blocked = blocked.view(chips, width)
    _neg, bits = draft_argmax.index_tables(logits.device, draft_argmax.chunk_for(vocab), vocab)
    by_chip = {chip: (col0, n) for chip, col0, n in cuts}
    writes = [[[int(blocked[chip].data_ptr()), width * 4]] if chip in by_chip else [] for chip in range(chips)]
    shared = common_chunk([n for _chip, _col0, n in cuts])
    kinds: list[tuple[str, int, int]] = []
    # 读的段点名（核心不按指针的 extent 判）：每颗只读自己那几列 logits、下标表的那一段、块内下标表，都是这颗自己有的，
    # 所以词表头的交换可以不做（`deferred_head_exchange`），核心也不补
    reads: list[list[list[int]] | None] = []
    for chip in range(chips):
        col0, n = by_chip.get(chip, (0, 0))
        chunk = (shared or draft_argmax.chunk_for(n)) if n else 0
        kinds.append(("tp_argmax", chunk, (n % chunk) if chunk else 0))
        if not n:
            reads.append(None)
            continue
        neg_local = draft_argmax.index_tables(logits.device, chunk, chunk)[0]
        reads.append(
            [
                _columns(logits, col0, n),
                [int(bits.data_ptr()) + col0 * 4, n * 4],
                [int(neg_local.data_ptr()), chunk * 4],
            ]
        )

    def launch(chip: int) -> None:
        col0, n = by_chip[chip]
        draft_argmax.launch_partial(logits[:, col0 : col0 + n], bits[col0 : col0 + n], blocked[chip], shared)

    _paired(writes, launch, reads, kinds=kinds)
    _exchange(blocked, "chip0", _record())
    return Partial(blocked=blocked, rows=rows, half=half, chips=[chip for chip, _c, _n in cuts])


def common_chunk(widths: list[int]) -> int | None:
    """各段共用的块长：不超过 `draft_argmax.CHUNK_MAX` 与最短段、能整除每一段的最大的 2 的幂（不小于 `LANES`）；没有回 `None`。
    共用块长、段长都是它的整倍数时各颗的 kernel 常量一样（块长、第二块起点），编出同一份镜像，成组发射只发一次（397B 的词表头切 16 颗是
    30 或 31 个 512 列的面板：块长 512）。"""
    from vllm_dope.layers import draft_argmax

    if not widths:
        return None
    chunk = draft_argmax.chunk_for(min(widths))
    while chunk >= draft_argmax.LANES:
        if all(n % chunk == 0 for n in widths):
            return chunk
        chunk //= 2
    return None


def head_argmax(
    compute: Callable[[], torch.Tensor], head: Any, fallback: Callable[[torch.Tensor], Any]
) -> tuple[torch.Tensor, Any]:
    """算 logits（`compute()`）再取贪心 argmax：做得了部分 argmax 交回 `(logits, Partial)`，否则 `(logits, fallback(logits))`。

    `VLLM_DOPE_TP_ARGMAX=0` 不做部分 argmax。录图时（缺省，`VLLM_DOPE_TP_ARGMAX_LOCAL` 不是 `0`）词表头算完不交换整行 logits（各颗只读自己那几列，
    见 `tensor_parallel.deferred_head_exchange`）：图里的 logits 只有本颗那几列是真的，只给部分 argmax 用；记下这块 logits，要读整行的人
    （摘要、落回上游的路）先调 `materialize` 补上交换。不在录图（预热、逐次发射）照旧交换。落回整行的 kernel 前先补上交换。"""
    import contextlib
    import os

    if os.environ.get("VLLM_DOPE_TP_ARGMAX", "1") == "0":
        logits = compute()
        return logits, fallback(logits)
    from vllm_dope import tensor_parallel

    local = os.environ.get("VLLM_DOPE_TP_ARGMAX_LOCAL", "1") != "0" and _capturing()
    held: list[tuple[Any, str, int]] = []
    scope = tensor_parallel.deferred_head_exchange() if local else contextlib.nullcontext(held)
    with scope as held:
        logits = compute()
    part = partial(logits, head)
    if part is not None:
        if held:
            _DEFERRED[int(logits.data_ptr())] = list(held)
        return logits, part
    tensor_parallel.finish_head_exchange(held)
    return logits, fallback(logits)


#: 录进图、词表头没交换的 logits（起址 → 记下的交换）：图里的那块缓冲常驻，每次重放之后都只有本颗那几列是真的。
_DEFERRED: dict[int, list[tuple[Any, str, int]]] = {}


def materialize(logits: torch.Tensor) -> bool:
    """`logits` 是录进图、词表头没交换的那块（或它开头的几行）时补上交换（整行、各颗都有），回 `True`；不是回 `False`。
    读整行 logits 的路（摘要、交回上游）先调它；图每重放一次都要再调（登记不清）。"""
    from vllm_dope import tensor_parallel

    held = _DEFERRED.get(int(logits.data_ptr()))
    if not held:
        return False
    tensor_parallel.finish_head_exchange(list(held))
    return True


def forget() -> None:
    """丢掉登记（整图全部重录、释放时）。"""
    _DEFERRED.clear()


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 - 没有垫片（CPU 上的测试）就不是在录图
        return False


def combine(words: npt.NDArray[Any], rows: int, half: int, chips: list[int]) -> npt.NDArray[np.int64]:
    """主机上合并：`words` 是读回的 f32 位型 `[芯粒数, PROGRAMS·4H]`（uint32 看）；回整行的下标 int64 `[行]`（规矩见模块文档）。"""
    raw = np.asarray(words).view(np.uint32).reshape(words.shape[0], -1)
    out = np.zeros(rows, dtype=np.int64)
    for r in range(rows):
        program, slot = (0, r) if r < half else (1, r - half)
        base = program * 4 * half + 4 * slot
        best_idx, best_val, have = 0, 0.0, False
        nan_idx = None
        for chip in chips:
            idx = int(raw[chip, base])
            value = float(raw[chip, base + 2 : base + 3].view(np.float32)[0])
            nan = float(raw[chip, base + 3 : base + 4].view(np.float32)[0]) != 0.0
            if nan:
                nan_idx = idx
                break
            if not have or value > best_val:
                best_idx, best_val, have = idx, value, True
        out[r] = nan_idx if nan_idx is not None else best_idx
    return out


def read_tokens(part: Partial, rows: int | None = None, why: str = "tp_argmax") -> npt.NDArray[np.int64]:
    """读回 chip0 上交换来的各段结果（一次读回），主机上合并；`rows` 给了只取前几行。"""
    from vllm_dope.standins._host import host_read

    words = host_read(part.blocked, why)
    tokens = combine(words, part.rows, part.half, part.chips)
    return tokens if rows is None else tokens[:rows]
