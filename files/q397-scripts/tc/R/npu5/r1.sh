#!/bin/bash
# R 路第 1 轮（件级 + L4）：① rbench：真形状（E 512）现状 w8t（S0）与新 w8t（S1）同种子各跑一遍，逐字节比 act / out、比计时；
# ② L4 批 1～16（paused）：S0 对 S1 各步摘要须逐位；③ L4 计时 S0、S1 各一遍。整模型另排（r2.sh）。
. $HOME/workspace/qwen397b/perf/R/common.sh
TS=$(date +%m%d-%H%M); R=$D/runs/r1-$TS; mkdir -p $R
say "RUN 开始 r1-$TS（$(head -1 $S1/VERSIONS)；CmaFree $(cma) kB）"
board_ok || { say "DONE r1-$TS"; exit 0; }
for side in 0 1; do
  SITE=$S0; [ $side = 1 ] && SITE=$S1
  ( . $Q/activate.sh; export PYTHONPATH=$SITE; cd $RR
    DOPEADAPTER_BOARD_WINDOW=yes timeout 900 python rbench.py run --out $R/bench$side --board 0 --board-lock external --repeat 5 > $R/bench$side.log 2>&1; echo "exit $?" >> $R/bench$side.log )
  say "  rbench S$side：$(tail -1 $R/bench$side.log)；CmaFree $(cma) kB"
  dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE r1-$TS"; exit 0; }
done
$Q/.venv/bin/python $RR/rbench.py compare $R/bench0 $R/bench1 > $R/bench-cmp.txt 2>&1; OKB=$?
while read -r line; do say "  $line"; done < $R/bench-cmp.txt
[ "${NO_L4:-0}" = 1 ] && { say "DONE r1-$TS"; exit 0; }
board_ok || { say "DONE r1-$TS"; exit 0; }
oneb $R l4-s0-dig $S0 PROBE_DIGEST=on
oneb $R l4-s1-dig $S1 PROBE_DIGEST=on
python3 $J/cmpb.py $R/l4-s0-dig $R/l4-s1-dig > $R/l4-cmp.txt 2>&1; OKL4=$?
say "对拍 L4 新 w8t 对 现状：$(cat $R/l4-cmp.txt | tr "\n" " ")"
board_ok || { say "DONE r1-$TS"; exit 0; }
DTOK=32 oneb $R l4-s0-perf $S0
DTOK=32 oneb $R l4-s1-perf $S1
say "件级逐字节 $([ $OKB = 0 ] && echo 全同 || echo 有不同)；L4 摘要 $([ $OKL4 = 0 ] && echo 全同 || echo 有不同)"
say "DONE r1-$TS"
