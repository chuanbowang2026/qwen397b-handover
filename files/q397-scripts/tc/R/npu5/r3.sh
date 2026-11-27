#!/bin/bash
# R 路第 3 轮（重跑整模型：r2-1126-1147 那遍整模型误用了 venv 的老 dopekern，作废）：整模型 TP16，融合版 integ3（vllm-dope perf/I3/vllm-dope、I3 的 site）只把 dopekern 换成 integ3 + R（tremble_perfR_i3），
# 不带层程序（lp-full 里批 1/2 的程序含旧 w8t 的 ELF，按 ELF 哈希绑，换了件绑不上；批 4/8/16 本来就不走层程序）：
# ① 4 条短提示 + 批 1/2/4/8/16（paused、固定 64 token、只数解码步去首步），token 对 integ3 r1（不带层程序）与 r2（带）逐个比；
# ② MTP k=3 批 1（KV 640 MiB、max-num-seqs 2，不带层程序），对 ① 的短提示逐 token 比、对 integ3 mtp-k3-nolp 比 token/s。
. $HOME/workspace/qwen397b/perf/I3/common.sh
I3D=$D; D=/data/ssd1t/tremble-qwen397b/perf/R/i3
say() { echo "$(date "+%F %T") [R] $*" >> $LOG; }
env_common() {
  . $Q/activate.sh
  export PYTHONPATH=$D/site:$I/vllm-dope:$Q/probe TRITON_CACHE_DIR=$I3D/triton-cache
  export VLLM_ENGINE_READY_TIMEOUT_S=14400 PROBE_BOARD=0 PROBE_BOARD_LOCK=external
  export PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host VLLM_DOPE_TP_MOE_NATIVE=decode,prefill VLLM_DOPE_MOE_W8A8=1
  if [ "${CHIPS:-16}" != 1 ]; then export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe; fi
}
export CMA_MIN=${CMA_MIN:-18000}
TS=$(date +%m%d-%H%M); R=$D/runs/r3-$TS; mkdir -p $R
say "RUN 开始 r3-$TS（$(cat $I/vllm-dope/COMMIT | head -1)；$(head -1 $D/site/VERSIONS)；CmaFree $(cma) kB）"
[ -e $D/site/dopekern ] && grep -q "+gc3a2550" <(ls $D/site) || { say "RUN 停：$D/site 里的 dopekern 不是 c3a2550"; say "DONE r3-$TS"; exit 0; }
gate || { say "DONE r3-$TS"; exit 0; }
# ⓪ 件级（几秒）：现状 w8t（I2 site）对 R 各版，同种子逐字节比、计时
RD=/data/ssd1t/tremble-qwen397b/perf/R; RB=$Q/perf/R/rbench.py
for v in "s0 /data/ssd1t/tremble-qwen397b/perf/I2/site" "64cded6 $RD/site4" "e913f9d $RD/site5"; do
  set -- $v; [ -d "$2/dopekern" ] || continue
  ( . $Q/activate.sh; export PYTHONPATH=$2; DOPEADAPTER_BOARD_WINDOW=yes timeout 900 python $RB run --out $R/bench-$1 --board 0 --board-lock external --repeat 5 > $R/bench-$1.log 2>&1; echo "exit $?" >> $R/bench-$1.log )
  [ $1 = s0 ] || { $Q/.venv/bin/python $RB compare $R/bench-s0 $R/bench-$1 > $R/bench-cmp-$1.txt 2>&1; say "件级 $1 对现状：$(grep -E "^r(4|16)_uniform|逐字节|不同" $R/bench-cmp-$1.txt | tr "\n" " " | tr -s " ")"; }
  dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE r3-$TS"; exit 0; }
done
gate || { say "DONE r3-$TS"; exit 0; }
full $R/full G_LAYER_STEPS=$D/steps-full-$TS || { say "DONE r3-$TS"; exit 0; }
say "对拍 整模型 integ3+R 对 integ3 r1（不带层程序，token）：$(python3 $I/cmpfull.py $I/runs/r1-1126-0258/full/run.json $R/full/run.json 2>&1 | tr "\n" " ")"
say "对拍 整模型 integ3+R 对 integ3 r2（带层程序，token）：$(python3 $I/cmpfull.py $I/runs/r2-1126-0915/full/run.json $R/full/run.json 2>&1 | tr "\n" " ")"
# ② 时间线拆分用：L4 不录图（逐次发射，每次发射带设备自报耗时），批 1、批 4 各一遍，日志留着按 kernel 汇总
gate || { say "DONE r3-$TS"; exit 0; }
BATCHES=1 DTOK=8 oneb $R l4-eager-b1 PROBE_DIGEST=off PROBE_GRAPH=
BATCHES=4 DTOK=8 oneb $R l4-eager-b4 PROBE_DIGEST=off PROBE_GRAPH=
[ "${NO_MTP:-1}" = 1 ] && { say "DONE r3-$TS"; exit 0; }
gate || { say "DONE r3-$TS"; exit 0; }
OUT=$R/mtp-k3-nolp; mkdir -p $OUT
NEED=24000000 memok || { say "RUN 停：主机可用内存 10 分钟都不到 24 GB，不跑 MTP"; say "DONE r3-$TS"; exit 0; }
say "RUN mtp-k3-nolp 开始（KV 640 MiB、层程序 无；CmaFree $(cma) kB）"
( env_common; export PROBE_JOURNAL=$OUT/journal PROBE_DIGEST=off MTP_K=3
  cd $I/vllm-dope
  { echo "MODEL=$FULL K=3"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|G_|MTP_|PYTHONPATH|TRITON)" | sort; cat $I/vllm-dope/COMMIT; cat $D/site/VERSIONS; } > $OUT/run.txt
  DOPEADAPTER_BOARD_WINDOW=yes timeout ${TIMEOUT:-7200} python $I/drive_M.py --model $FULL --out $OUT/run.json --mode strict \
    --pool-mib 29858 --kv-mib 640 --max-model-len 4096 --max-num-seqs 2 --prompts 4 --tokens 64 > $OUT/run.log 2>&1
  echo "exit $?" >> $OUT/run.log )
journalctl -k --since "-3h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
python3 $I/cmp_M.py $R/full/run.json $OUT/run.json > $OUT/summary.txt 2>&1
say "RUN mtp-k3-nolp 结束：$(tail -1 $OUT/run.log)；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行（对照：本轮整模型不开 MTP 的短提示）"
while read -r line; do say "  $line"; done < $OUT/summary.txt
say "DONE r3-$TS"
