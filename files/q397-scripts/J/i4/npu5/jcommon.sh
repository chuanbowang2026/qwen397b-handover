# J 路 integ4 上板公用：借 integ4 的 common.sh（代码、site、闸、oneb/full/mtp/step 都用它的，只读），日志标 [J]。
. /data/ssd1t/tremble-qwen397b/perf/I4/common.sh
JD=/data/ssd1t/tremble-qwen397b/perf/J/i4
say() { echo "$(date "+%F %T") [J] $*" >> $LOG; }
# dev <运行目录> <名字> [批列表]：日志里图重放的设备时间按批拆开（jobsb.py）
dev() { say "  设备 $2：$(python3 $JD/jobsb.py $1/$2/journal/mm ${3:-1,2,4,8,16} 2>&1 | tail -1)"; }
