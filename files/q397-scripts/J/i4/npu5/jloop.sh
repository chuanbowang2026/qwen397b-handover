#!/bin/bash
# J 路外层（不持锁，同 integ4 的 loop.sh，只是 TAG=J）：主机静了才经 board-hold.sh 排队，拿锁跑 <轮脚本>（可续跑），
# 放锁后没跑完就再等主机静、再排队；有 STOPPED（闸停）或跑完（ALLDONE）就退出。用法：RDIR=<运行目录> [LP=<层程序目录>] jloop.sh <轮脚本>
. /data/ssd1t/tremble-qwen397b/perf/J/i4/jcommon.sh
SCRIPT=$1; mkdir -p $RDIR
for n in $(seq ${TRIES:-8}); do
  [ -e $RDIR/ALLDONE ] && exit 0
  [ -e $D/STOPPED ] && exit 0
  quiet ${LWAIT:-21600} || { say "jloop：6 小时内主机一直不静，不再排队（$(basename $RDIR)）"; exit 0; }
  say "jloop：主机静了（可用 $(memav) kB），第 $n 次排队 $(basename $RDIR)"
  (cd $Q && RDIR=$RDIR LP=$LP TAG=J RUN_SCRIPT=$SCRIPT AUTORUN=1 ./board-hold.sh)
  sleep 60
done
say "jloop：排了 ${TRIES:-8} 次仍没跑完 $(basename $RDIR)，停"
