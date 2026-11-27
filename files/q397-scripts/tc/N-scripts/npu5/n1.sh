#!/bin/bash
# N 路第 1 轮：① L2 关 MoE W8A8：TP16 对单芯粒逐位（3 条提示，含 17 行以上的预填：路由原生件不封顶）；TP16 两条提示对 I2 r1 l2-tp16-m0 逐位；
# ② L4 TP16 W8A8：新缺省（路由原生件不封顶、小预填走解码件、预读、分段计时）对旧（ROUTE_NATIVE_ROWS=16、PREFILL_CHUNKS=0、预读关）——TTFT 与 tokens，冷页缓存；
# ③ 整模型 TP16（同 I2 r2 的配置 + 新缺省 + 分段计时）：6 条短提示（I2 的 4 条 + 约 45、100 token 两条）、批 1/2/4/8/16。
. $HOME/workspace/qwen397b/perf/N/common.sh
TS=$(date +%m%d-%H%M); R=$I/runs/n1-$TS; mkdir -p $R
say "RUN 开始 n1-$TS（$(cat $I/vllm-dope/COMMIT)；$(head -1 $SITE/VERSIONS)；CmaFree $(cma) kB）"
dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; say "DONE n1-$TS"; exit 0; }
L2=/data/ssd1t/tremble-qwen397b/runs/ckpt-l2; L4=/data/ssd1t/tremble-qwen397b/runs/ckpt-l4
PROMPTS=("$P1" "$P2" "$P5")
CHIPS=1 MODEL=$L2 POOL=29858 MAXT=8 one $R l2-single-m0 PROBE_DIGEST=on VLLM_DOPE_MOE_W8A8=0
MODEL=$L2 POOL=6144 MAXT=8 one $R l2-tp16-m0 PROBE_DIGEST=on VLLM_DOPE_MOE_W8A8=0
cmpr "L2 MoE W8A16 单芯粒对 TP16（3 条，含 >16 行预填）" $R/l2-single-m0 $R/l2-tp16-m0
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE n1-$TS"; exit 0; }
PROMPTS=("$P1" "$P2")
MODEL=$L2 POOL=6144 MAXT=8 one $R l2-tp16-m0-2p PROBE_DIGEST=on VLLM_DOPE_MOE_W8A8=0
cmpr "L2 TP16 两条 对 I2 r1 l2-tp16-m0（路由原生件 17 行与 Triton 件逐字节）" $Q/perf/I2/runs/r1-1125-1710/l2-tp16-m0 $R/l2-tp16-m0-2p
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE n1-$TS"; exit 0; }
PROMPTS=("$P1" "$P5" "$P6" "$P1" "$P5" "$P6")
COLD=1 MODEL=$L4 POOL=8192 MAXT=8 one $R l4-new PROBE_DIGEST=off VLLM_DOPE_LOAD_PROFILE=1
COLD=1 MODEL=$L4 POOL=8192 MAXT=8 one $R l4-old PROBE_DIGEST=off VLLM_DOPE_LOAD_PROFILE=1 VLLM_DOPE_LOAD_PREFETCH=0 VLLM_DOPE_ROUTE_NATIVE_ROWS=16 VLLM_DOPE_TP_MOE_PREFILL_CHUNKS=0
say "L4 新/旧 TTFT 与 tokens：$(python3 $I/ttft.py $R/l4-old $R/l4-new 2>&1)"
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE n1-$TS"; exit 0; }
[ "${NO_FULL:-0}" = 1 ] && { say "DONE n1-$TS（不跑整模型）"; exit 0; }
MODEL=${MODEL_FULL:-/data/ssd1t/tremble-qwen397b/Qwen3.5-397B-A17B-FP8}
OUT=$R/full; mkdir -p $OUT
NEED=24000000 memok || { say "RUN 停：主机可用内存 10 分钟都不到 24 GB"; say "DONE n1-$TS"; exit 0; }
say "RUN full 开始（CmaFree $(cma) kB；MemAvailable $(grep MemAvailable /proc/meminfo | awk '{print $2}') kB；load $(cut -d' ' -f1-3 /proc/loadavg)）"
(
  . $Q/activate.sh
  export PYTHONPATH=$SITE:$I/vllm-dope:$Q/probe TRITON_CACHE_DIR=$D/triton-cache
  export VLLM_ENGINE_READY_TIMEOUT_S=14400 PROBE_BOARD=0 PROBE_BOARD_LOCK=external PROBE_JOURNAL=$OUT/journal
  export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host PROBE_DIGEST=off
  export VLLM_DOPE_MOE_W8A8=1 VLLM_DOPE_TP_MOE_NATIVE=decode,prefill VLLM_DOPE_LOAD_PROFILE=1
  [ -n "${LP:-/data/ssd1t/tremble-qwen397b/perf/I2/lp-l4}" ] && export G_LAYER_PROGRAMS=${LP:-/data/ssd1t/tremble-qwen397b/perf/I2/lp-l4}
  [ -n "${EXTRA_ENV:-}" ] && export $EXTRA_ENV
  cd $I/vllm-dope
  { echo "MODEL=$MODEL"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|G_|PYTHONPATH|TRITON)" | sort; cat $I/vllm-dope/COMMIT; cat $SITE/VERSIONS; } > $OUT/run.txt
  grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-before.txt
  ( while sleep 30; do echo "$(date +%T) $(cut -d' ' -f1-3 /proc/loadavg) $(grep -E 'MemAvailable|^Cached' /proc/meminfo | awk '{printf "%s %d MiB ", $1, $2/1024}')"; done ) > $OUT/host-load.txt 2>&1 &
  W=$!
  DOPEADAPTER_BOARD_WINDOW=yes timeout ${TIMEOUT:-10800} python $I/drive_N.py --model $MODEL --out $OUT/run.json --mode strict \
    --pool-mib ${POOL_MIB:-29858} --kv-mib ${KV_MIB:-1280} --max-model-len ${MML:-8192} --max-num-seqs 16 \
    --short 6 --short-tokens 64 --batches ${BATCHES:-1,2,4,8,16} --decode-tokens 64 > $OUT/run.log 2>&1
  echo "exit $?" >> $OUT/run.log
  kill $W
  grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-after.txt
)
journalctl -k --since "-4h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
python3 - $OUT/run.json > $OUT/summary.txt 2>&1 <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print("ok", r.get("ok"), "engine_up_s", r.get("engine_up_s"), "kv_tokens", r.get("kv_cache_size_tokens"), "rss_peak_MiB", (r.get("rss_peak") or 0) >> 20)
for t in r.get("ttft", []):
    pre = [s[0] for s in t["steps"] if s[1] == 0 and s[2] > 0]
    print(f"short ttft {t['ttft_s']} s ({t['prompt_tokens']} tok, 预填步 {pre}) decode {t['decode_tok_per_s']} tok/s | {t['prompt'][:20]} -> {t['text'][:70]!r}")
for b in r.get("batches", []):
    print(f"batch {b['batch']}: {b['tok_per_s']} tok/s, step median {b['step_ms_median']} ms")
if r.get("error"):
    print("error", r["error"]["type"], r["error"]["message"][:600])
PY
grep -E "装载分段累计 全部|Loading weights took|Model loading took|Graph capturing finished" $OUT/run.log | cut -c1-400 > $OUT/load-summary.txt
say "RUN full 结束：$(tail -1 $OUT/run.log)；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行"
while read -r line; do say "  $line"; done < $OUT/summary.txt
while read -r line; do say "  $(echo "$line" | sed -E 's/^.*\] //')"; done < $OUT/load-summary.txt
say "DONE n1-$TS"
