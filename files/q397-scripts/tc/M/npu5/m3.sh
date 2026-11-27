#!/bin/bash
# M3 上板（board-hold.sh 拿锁后调；不自己拿锁）：MTP k=3 批 1，tremble_perfM3（integ4 246a345 + 部分 argmax、词表头不交换、时间戳），I4 的 site（dopekern b64f61a），
# 配置同 I4 的 mtp-k3-nolp（KV 640 MiB、max-num-seqs 2、不带层程序），对 I4 的整模型（r1-1126-1741/full）逐 token 比；VARS 里每项一遍（名字:环境），带日志与主机时间戳。
Q=$HOME/workspace/qwen397b; M=$Q/perf/M3; D=/data/ssd1t/tremble-qwen397b/perf/I4
LOG=$Q/board-hold.log
say() { echo "$(date "+%F %T") [M] $*" >> $LOG; }
cma() { grep CmaFree /proc/meminfo | awk '{print $2}'; }
dma_bad() { journalctl -k --since "-3h" 2>/dev/null | grep -qE "transfer interrupted|Failed to allocate DMA"; }
memok() { for i in $(seq 120); do [ $(grep MemAvailable /proc/meminfo | awk '{print $2}') -gt ${NEED:-24000000} ] && return 0; sleep 5; done; return 1; }
TS=$(date +%m%d-%H%M); R=/data/ssd1t/tremble-qwen397b/perf/M/runs/m3-$TS; mkdir -p $R
say "RUN 开始 m3-$TS（$(cat $M/vllm-dope/COMMIT)；$(head -1 $D/site/VERSIONS)；CmaFree $(cma) kB）"
dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; say "DONE m3-$TS"; exit 0; }
MODEL=/data/ssd1t/tremble-qwen397b/Qwen3.5-397B-A17B-FP8
# VARS：空格分开的「名字:环境（逗号分开）」；缺省两遍：def（全开）、pick0（起草第 0 步全部行算 lm_head，查接受率）
K=3
for V in ${VARS:-def: pick0:VLLM_DOPE_MTP_PICK=0}; do
  NAME=${V%%:*}; VENV=${V#*:}
  OUT=$R/$NAME; mkdir -p $OUT
  memok || { say "RUN 停：主机可用内存 10 分钟都不到 24 GB"; break; }
  say "RUN $NAME 开始（$VENV；KV 640 MiB、层程序 无；CmaFree $(cma) kB）"
  (
    . $Q/activate.sh
    export PYTHONPATH=$D/site:$M/vllm-dope:$Q/probe TRITON_CACHE_DIR=/data/ssd1t/tremble-qwen397b/perf/I4/triton-cache
    export VLLM_ENGINE_READY_TIMEOUT_S=14400 PROBE_BOARD=0 PROBE_BOARD_LOCK=external PROBE_JOURNAL=$OUT/journal
    export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host PROBE_DIGEST=off
    export VLLM_DOPE_MOE_W8A8=1 VLLM_DOPE_TP_MOE_NATIVE=decode,prefill MTP_K=$K
    [ -n "$VENV" ] && export ${VENV//,/ }
    export VLLM_DOPE_MTP_TIMES=$OUT/times.txt
    cd $M/vllm-dope
    { echo "MODEL=$MODEL K=$K"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|G_|MTP_|PYTHONPATH|TRITON)" | sort; cat $M/vllm-dope/COMMIT; cat $D/site/VERSIONS; } > $OUT/run.txt
    DOPEADAPTER_BOARD_WINDOW=yes timeout ${TIMEOUT:-7200} python $Q/perf/M/drive_M.py --model $MODEL --out $OUT/run.json --mode strict \
      --pool-mib 29858 --kv-mib 640 --max-model-len 4096 --max-num-seqs 2 --prompts 4 --tokens 64 > $OUT/run.log 2>&1
    echo "exit $?" >> $OUT/run.log
  )
  journalctl -k --since "-3h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
  python3 $Q/perf/M/cmp_M.py /data/ssd1t/tremble-qwen397b/perf/I4/runs/r1-1126-1741/full/run.json $OUT/run.json > $OUT/summary.txt 2>&1
  say "RUN $NAME 结束：$(tail -1 $OUT/run.log)；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行"
  while read -r line; do say "  $line"; done < $OUT/summary.txt
  grep -h "MTP 起草" $OUT/run.log | tail -1 | cut -c60-200 | while read -r line; do say "  $line"; done
  dma_bad && { say "RUN 停：内核 DMA 报错"; break; }
done
say "DONE m3-$TS"
