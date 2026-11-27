#!/bin/bash
# J 路 integ4 导出轮（可续跑；jloop.sh 外层排队）：整模型 TP16 不带层程序跑一遍，导出各档录下的各步（$R/full/steps，出层程序用），
# 顺带 4 条短提示 + 批 1/2/4/8/16（不带层程序的同轮基线）；再开 MTP k=3 批 1 导出一遍（$R/mtp-exp/steps：MTP 验证步那几张图——
# 目标模型 k+1 行、起草器的图，与普通批 4 的图件与实参可能不同，层程序要从这份出）。运行目录 $R 由 jloop.sh 给（RDIR）。
export START="$(date "+%F %T")"
. /data/ssd1t/tremble-qwen397b/perf/J/i4/jcommon.sh
R=$RDIR; mkdir -p $R
say "RUN 开始/续 $(basename $R)（导出轮；$(head -1 $CODE/COMMIT | cut -c1-60)…；CmaFree $(cma) kB、MemAvailable $(memav) kB）"
[ -e $D/STOPPED ] && { say "RUN 停：有 $D/STOPPED（闸停过），不上板"; exit 0; }
s_full() { full $R/full G_LAYER_STEPS=$R/full/steps; du -sh $R/full/steps 2>&1 | while read -r line; do say "  导出 $line"; done; }
s_mtp() { mtp $R/mtp-exp $R/full/run.json G_LAYER_STEPS=$R/mtp-exp/steps; du -sh $R/mtp-exp/steps 2>&1 | while read -r line; do say "  导出（MTP）$line"; done; }
step full s_full
[ "${NO_MTP_EXPORT:-0}" = 1 ] || step mtp-exp s_mtp
touch $R/ALLDONE; say "DONE $(basename $R)"
