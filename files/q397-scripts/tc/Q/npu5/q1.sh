#!/bin/bash
# Q 路第 1 轮（MoE W8A8 解码按专家分组）：① 件级：真形状（E 512）按路由排 / 分组两种件同输入逐字节比 + 计时（qbench.py），门禁用例对 KS1 参照逐字节（board_ab）；
# ② L4 批 1～16 各步摘要：分组关（TORCH_DOPE_MOE_W8G=0，即现状）对开，须逐位；L4 计时开、关各一遍；③ L2 两边关 W8A8：TP16 对单芯粒须逐位；
# ④ 都逐位才上整模型 TP16（integ2 缺省配置 + I2 层程序，分组开）：4 条短提示（固定 64 token）、批 1/2/4/8/16，tokens 对 I2 基线。
. $HOME/workspace/qwen397b/perf/Q/common.sh
TS=$(date +%m%d-%H%M); R=$D/runs/q1-$TS; mkdir -p $R
say "RUN 开始 q1-$TS（$(cat $QQ/vllm-dope/COMMIT)；$(head -1 $D/site/VERSIONS)；CmaFree $(cma) kB）"
dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; say "DONE q1-$TS"; exit 0; }
[ "$(cma)" -lt 20000 ] && { say "RUN 停：CmaFree $(cma) kB 偏低，不上板"; say "DONE q1-$TS"; exit 0; }
OK=1
( . $Q/activate.sh; export PYTHONPATH=$D/site; cd $QQ
  DOPEADAPTER_BOARD_WINDOW=yes timeout 1200 python qbench.py --out $R/bench --board 0 --board-lock external --repeat 5 > $R/bench.log 2>&1; echo "exit $?" >> $R/bench.log
  DOPEADAPTER_BOARD_WINDOW=yes timeout 1200 python $Q/perf/A/board_ab_a.py run --out $D/ab --board 0 --board-lock external --repeat 3 > $D/ab/run.log 2>&1; echo "exit $?" >> $D/ab/run.log )
cp $D/ab/ab.json $R/ab.json 2>/dev/null
python3 - $R > $R/bench-sum.txt 2>&1 <<'PY'
import json, sys, pathlib
R = pathlib.Path(sys.argv[1])
b = json.loads((R / "bench/bench.json").read_text())["rows"]
bad = [r for r in b if not (r["act_same"] and r["out_same"])]
print("bench", len(b), "例", "全逐字节相同" if b and not bad else f"不同 {len(bad)} 例")
for r in b:
    print(f"r{r['rows']} {r['kind']:7s} 专家 {r['distinct']:3d}/{r['routes']:3d} gu {r['gu_w8t_us']}→{r['gu_w8g_us']} dn {r['dn_w8t_us']}→{r['dn_w8g_us']} us")
a = json.loads((R / "ab.json").read_text())["rows"]
nb = [x for x in a if not x.get("exact")]
print("ab", len(a), "例", "全对 KS1 参照逐字节" if a and not nb else f"不同 {len(nb)} 例：" + "; ".join(f"{x['kernel']}/{x['case']}" for x in nb))
sys.exit(1 if bad or nb or not b or not a else 0)
PY
[ $? = 0 ] || OK=0
while read -r line; do say "  $line"; done < $R/bench-sum.txt
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE q1-$TS"; exit 0; }
oneb $R l4-off-dig PROBE_DIGEST=on TORCH_DOPE_MOE_W8G=0
oneb $R l4-on-dig PROBE_DIGEST=on
OKL4=0; python3 $J/cmpb.py $R/l4-off-dig $R/l4-on-dig > $R/l4-cmp.txt 2>&1 && OKL4=1
say "对拍 L4 分组开 对 关（现状）：$(cat $R/l4-cmp.txt)"
[ $OKL4 = 1 ] || OK=0
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE q1-$TS"; exit 0; }
DTOK=32 oneb $R l4-off-perf TORCH_DOPE_MOE_W8G=0
DTOK=32 oneb $R l4-on-perf
CHIPS=1 MODEL=$L2 POOL=29858 MAXT=8 one $R l2-single-m0 PROBE_DIGEST=on VLLM_DOPE_MOE_W8A8=0
MODEL=$L2 POOL=6144 MAXT=8 one $R l2-tp16-m0 PROBE_DIGEST=on VLLM_DOPE_MOE_W8A8=0
OKL2=0; python3 $I/cmp.py $R/l2-single-m0 $R/l2-tp16-m0 > $R/l2-cmp.txt 2>&1 && OKL2=1
say "对拍 L2 两边关 W8A8：单芯粒 对 TP16：$(cat $R/l2-cmp.txt)；对 I2 r1 的 TP16：$(python3 $I/cmp.py $I/runs/r1-1125-1710/l2-tp16-m0 $R/l2-tp16-m0 2>&1)"
[ $OKL2 = 1 ] || OK=0
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE q1-$TS"; exit 0; }
[ $OK = 1 ] || [ "${FORCE_FULL:-0}" = 1 ] || { say "有不逐位的，不上整模型"; say "DONE q1-$TS"; exit 0; }
[ "${NO_FULL:-0}" = 1 ] && { say "DONE q1-$TS"; exit 0; }
MODEL=/data/ssd1t/tremble-qwen397b/Qwen3.5-397B-A17B-FP8
LP=/data/ssd1t/tremble-qwen397b/perf/I2/lp-l4
OUT=$R/full; mkdir -p $OUT
NEED=24000000 memok || { say "RUN 停：主机可用内存 10 分钟都不到 24 GB"; say "DONE q1-$TS"; exit 0; }
say "RUN full 开始（分组开；层程序 $LP；CmaFree $(cma) kB）"
(
  . $Q/activate.sh
  export PYTHONPATH=$D/site:$QQ/vllm-dope:$Q/probe TRITON_CACHE_DIR=$TC
  export VLLM_ENGINE_READY_TIMEOUT_S=14400 PROBE_BOARD=0 PROBE_BOARD_LOCK=external PROBE_JOURNAL=$OUT/journal
  export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host PROBE_DIGEST=off
  export VLLM_DOPE_MOE_W8A8=1 VLLM_DOPE_TP_MOE_NATIVE=decode,prefill G_LAYER_PROGRAMS=$LP
  cd $QQ/vllm-dope
  { echo "MODEL=$MODEL"; env | grep -E "^(PROBE_|VLLM_DOPE_|TORCH_DOPE_|DOPE_|G_|PYTHONPATH|TRITON)" | sort; cat $QQ/vllm-dope/COMMIT; cat $D/site/VERSIONS; } > $OUT/run.txt
  grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-before.txt
  DOPEADAPTER_BOARD_WINDOW=yes P_SUBMIT=paused timeout ${TIMEOUT:-10800} python $Q/perf/P/drive_P.py --model $MODEL --out $OUT/run.json --mode strict \
    --pool-mib 29858 --kv-mib 1280 --max-model-len 8192 --max-num-seqs 16 \
    --short 4 --short-tokens 64 --batches 1,2,4,8,16 --decode-tokens 64 > $OUT/run.log 2>&1
  echo "exit $?" >> $OUT/run.log
  grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-after.txt
)
journalctl -k --since "-4h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
python3 - $OUT/run.json > $OUT/summary.txt 2>&1 <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print("ok", r.get("ok"), "engine_up_s", r.get("engine_up_s"), "kv_tokens", r.get("kv_cache_size_tokens"), "rss_peak_MiB", (r.get("rss_peak") or 0) >> 20)
for t in r.get("ttft", []):
    print(f"short ttft {t['ttft_s']} s decode {t['decode_tok_per_s']} tok/s ({t.get('decode_steps')} 步) | {t['prompt']} -> {t['text'][:120]!r}")
for b in r.get("batches", []):
    print(f"batch {b['batch']}: {b['tok_per_s']} tok/s, step median {b['step_ms_median']} ms ({b['steps_all_decoding']} steps)")
if r.get("error"):
    print("error", r["error"]["type"], r["error"]["message"][:600])
PY
python3 $J/cmpfull.py $I/runs/r2-1125-1736/full/run.json $OUT/run.json > $OUT/cmp-base.txt 2>&1
JF=$(ls -d $J/runs/j2-*/full 2>/dev/null | tail -1); [ -s "$JF/run.json" ] && { echo -n "；对 J2 整模型（同一套 paused 提交）：" >> $OUT/cmp-base.txt; python3 $J/cmpfull.py $JF/run.json $OUT/run.json >> $OUT/cmp-base.txt 2>&1; }
say "RUN full 结束：$(tail -1 $OUT/run.log)；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行；对 I2 基线：$(cat $OUT/cmp-base.txt | tr "\n" " ")"
while read -r line; do say "  $line"; done < $OUT/summary.txt
say "DONE q1-$TS"
