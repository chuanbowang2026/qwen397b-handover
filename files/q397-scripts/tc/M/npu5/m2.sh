#!/bin/bash
# M2 上板（board-hold.sh 拿锁后调；不自己拿锁）：MTP k=3 批 1，起草与簿记收进图 / 主机已知（tremble_perfM2），R 的 site（dopekern c3a2550），
# 配置同 R 的 mtp-k3-nolp（KV 640 MiB、max-num-seqs 2、不带层程序），对 I2 的整模型短提示逐 token 比，带日志供时间线拆分。
Q=$HOME/workspace/qwen397b; M=$Q/perf/M2; D=/data/ssd1t/tremble-qwen397b/perf/R/i3
LOG=$Q/board-hold.log
say() { echo "$(date "+%F %T") [M] $*" >> $LOG; }
cma() { grep CmaFree /proc/meminfo | awk '{print $2}'; }
dma_bad() { journalctl -k --since "-3h" 2>/dev/null | grep -qE "transfer interrupted|Failed to allocate DMA"; }
memok() { for i in $(seq 120); do [ $(grep MemAvailable /proc/meminfo | awk '{print $2}') -gt ${NEED:-24000000} ] && return 0; sleep 5; done; return 1; }
TS=$(date +%m%d-%H%M); R=/data/ssd1t/tremble-qwen397b/perf/M/runs/m2-$TS; mkdir -p $R
say "RUN 开始 m2-$TS（$(cat $M/vllm-dope/COMMIT)；$(head -1 $D/site/VERSIONS)；CmaFree $(cma) kB）"
dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; say "DONE m2-$TS"; exit 0; }
MODEL=/data/ssd1t/tremble-qwen397b/Qwen3.5-397B-A17B-FP8
for K in ${KS:-3}; do
  OUT=$R/k$K; mkdir -p $OUT
  memok || { say "RUN 停：主机可用内存 10 分钟都不到 24 GB"; break; }
  say "RUN k=$K 开始（KV 640 MiB、层程序 无；CmaFree $(cma) kB）"
  (
    . $Q/activate.sh
    export PYTHONPATH=$D/site:$M/vllm-dope:$Q/probe TRITON_CACHE_DIR=/data/ssd1t/tremble-qwen397b/perf/I3/triton-cache
    export VLLM_ENGINE_READY_TIMEOUT_S=14400 PROBE_BOARD=0 PROBE_BOARD_LOCK=external PROBE_JOURNAL=$OUT/journal
    export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host PROBE_DIGEST=off
    export VLLM_DOPE_MOE_W8A8=1 VLLM_DOPE_TP_MOE_NATIVE=decode,prefill MTP_K=$K
    [ -n "${EXTRA_ENV:-}" ] && export $EXTRA_ENV
    cd $M/vllm-dope
    { echo "MODEL=$MODEL K=$K"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|G_|MTP_|PYTHONPATH|TRITON)" | sort; cat $M/vllm-dope/COMMIT; cat $D/site/VERSIONS; } > $OUT/run.txt
    DOPEADAPTER_BOARD_WINDOW=yes timeout ${TIMEOUT:-7200} python $Q/perf/M/drive_M.py --model $MODEL --out $OUT/run.json --mode strict \
      --pool-mib 29858 --kv-mib 640 --max-model-len 4096 --max-num-seqs 2 --prompts 4 --tokens 64 > $OUT/run.log 2>&1
    echo "exit $?" >> $OUT/run.log
  )
  journalctl -k --since "-3h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
  python3 $Q/perf/M/cmp_M.py $Q/perf/I2/runs/r2-1125-1736/full/run.json $OUT/run.json > $OUT/summary.txt 2>&1
  say "RUN k=$K 结束：$(tail -1 $OUT/run.log)；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行"
  while read -r line; do say "  $line"; done < $OUT/summary.txt
  grep -h "MTP 起草" $OUT/run.log | tail -1 | cut -c60-200 | while read -r line; do say "  $line"; done
  dma_bad && { say "RUN 停：内核 DMA 报错"; break; }
done
say "DONE m2-$TS"
