# R 路上板公用（board-hold.sh 调的 r*.sh 来 source；不自己拿锁）。代码：P 路那份 vllm-dope（integ2 3d70793 + 驱动 add_paused）；
# 私有 site：S0 = I2 的 site（现状 w8t），S1 = 它的副本换 dopekern（R 轮子）。产物在 $D。
Q=$HOME/workspace/qwen397b; RR=$Q/perf/R; P=$Q/perf/P; I=$Q/perf/I2; J=$Q/perf/J; D=/data/ssd1t/tremble-qwen397b/perf/R
S0=/data/ssd1t/tremble-qwen397b/perf/I2/site; S1=$D/site
TC=/data/ssd1t/tremble-qwen397b/perf/I2/triton-cache
LOG=$Q/board-hold.log
L2=/data/ssd1t/tremble-qwen397b/runs/ckpt-l2; L4=/data/ssd1t/tremble-qwen397b/runs/ckpt-l4
say() { echo "$(date "+%F %T") [R] $*" >> $LOG; }
cma() { grep CmaFree /proc/meminfo | awk '{print $2}'; }
dma_bad() { journalctl -k --since "-3h" 2>/dev/null | grep -qE "transfer interrupted|Failed to allocate DMA"; }
board_ok() { dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; return 1; }; [ "$(cma)" -lt ${CMA_MIN:-18000} ] && { say "RUN 停：CmaFree $(cma) kB 偏低，不上板"; return 1; }; return 0; }
memok() { for i in $(seq 120); do [ $(grep MemAvailable /proc/meminfo | awk '{print $2}') -gt ${NEED:-16000000} ] && return 0; sleep 5; done; return 1; }
# oneb <运行目录> <名字> <site> [环境 K=V ...]：L4 TP16 批量（drive_P.py，P_SUBMIT=paused），MoE W8A8 缺省配置同 integ2 整模型
oneb() { R=$1; NAME=$2; SITE=$3; shift 3; OUT=$R/$NAME; mkdir -p $OUT
  memok || { say "主机可用内存不够，跳过 $NAME"; return; }
  say "RUN $NAME 开始（CmaFree $(cma) kB）"
  ( . $Q/activate.sh
    export PYTHONPATH=$SITE:$P/vllm-dope:$Q/probe TRITON_CACHE_DIR=$TC
    export VLLM_ENGINE_READY_TIMEOUT_S=14400 PROBE_BOARD=0 PROBE_BOARD_LOCK=external PROBE_JOURNAL=$OUT/journal
    export PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host VLLM_DOPE_TP_MOE_NATIVE=decode,prefill VLLM_DOPE_MOE_W8A8=1
    export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe PROBE_DIGEST=off
    export "$@"
    cd $P/vllm-dope
    { echo "MODEL=${MODEL:-$L4} BATCHES=${BATCHES:-1,2,4,8,16} DTOK=${DTOK:-12} SITE=$SITE"; env | grep -E "^(PROBE_|VLLM_DOPE_|TORCH_DOPE_|DOPE_|G_|PYTHONPATH|TRITON)" | sort; cat $P/vllm-dope/COMMIT; cat $SITE/VERSIONS; } > $OUT/run.txt
    DOPEADAPTER_BOARD_WINDOW=yes P_SUBMIT=paused timeout ${TIMEOUT:-2400} python $P/drive_P.py --model ${MODEL:-$L4} --out $OUT/run.json --mode strict \
      --pool-mib ${POOL:-8192} --kv-mib ${KVM:-128} --max-model-len ${MML:-512} --max-num-seqs 16 \
      --short 0 --batches ${BATCHES:-1,2,4,8,16} --decode-tokens ${DTOK:-12} > $OUT/run.log 2>&1
    echo "exit $?" >> $OUT/run.log )
  journalctl -k --since "-1h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
  say "RUN $NAME 结束：$(tail -1 $OUT/run.log)；$(python3 $J/sumb.py $OUT/run.json 2>&1 | tr "\n" " ")；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行"; }
