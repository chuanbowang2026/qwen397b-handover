#!/bin/bash
# J 路 integ4 验证轮（可续跑；jloop.sh 外层排队）：层程序目录 $LP（RDIR/LP 由 jloop.sh 给）
# ① L4 TP16 不带 / 带层程序各跑批 1–16（paused、摘要开），逐位比；② L4 不带 / 带各测一遍速度（设备时间按批拆）；
# ③ L4 逐位才上整模型带层程序：4 条短提示 + 批 1/2/4/8/16，token 对 integ4 不带层程序（$REF）比；④ MTP k=3 批 1 带层程序（验证步走 4 行档），对 ③ 短提示逐 token。
export START="$(date "+%F %T")"
. /data/ssd1t/tremble-qwen397b/perf/J/i4/jcommon.sh
R=$RDIR; mkdir -p $R
REF=${REF:-$(ls -d $D/runs/r1-*/full/run.json 2>/dev/null | tail -1)}
say "RUN 开始/续 $(basename $R)（验证轮；层程序 $LP $(python3 -c "import json;print(len(json.load(open('$LP/MANIFEST.json'))['programs']))" 2>&1) 份；对照 $REF；已完成：$(cd $R && ls *.done 2>/dev/null | tr '\n' ' ')）"
[ -e $D/STOPPED ] && { say "RUN 停：有 $D/STOPPED（闸停过），不上板"; exit 0; }
[ -s $LP/MANIFEST.json ] || { say "RUN 停：$LP 没有层程序清单"; exit 0; }
s_nolp() { oneb $R l4-nolp; }
s_lp() { oneb $R l4-lp G_LAYER_PROGRAMS=$LP
  if python3 $T/cmpP.py $R/l4-nolp $R/l4-lp > $R/lp-cmp.txt 2>&1; then touch $R/BITWISE; fi
  say "对拍 L4 带层程序 对 不带：$(tr "\n" " " < $R/lp-cmp.txt)；$(grep -o "换上 [0-9]* 处" $R/l4-lp/lp-lines.txt | sort | uniq -c | tr "\n" " ")"; }
s_nolpp() { DTOK=32 oneb $R l4-nolp-perf PROBE_DIGEST=off; dev $R l4-nolp-perf; }
s_lpp() { DTOK=32 oneb $R l4-lp-perf PROBE_DIGEST=off G_LAYER_PROGRAMS=$LP; dev $R l4-lp-perf; }
s_full() { [ -e $R/BITWISE ] || { say "L4 不逐位，不上整模型"; return 0; }
  full $R/full-lp G_LAYER_PROGRAMS=$LP
  say "对拍 整模型 带层程序 对 不带（$REF，token）：$(python3 $T/cmpfull.py $REF $R/full-lp/run.json 2>&1 | tr "\n" " ")；$(grep -o "换上 [0-9]* 处" $R/full-lp/lp-lines.txt | sort | uniq -c | tr "\n" " ")"; }
s_mtp() { [ -e $R/BITWISE ] && [ -s $R/full-lp/run.json ] || return 0; mtp $R/mtp-k3-lp $R/full-lp/run.json G_LAYER_PROGRAMS=$LP; }
step l4-nolp s_nolp
step l4-lp s_lp
step l4-nolp-perf s_nolpp
step l4-lp-perf s_lpp
step full-lp s_full
step mtp-k3-lp s_mtp
touch $R/ALLDONE; say "DONE $(basename $R)"
