#!/bin/bash
# R 路 integ3 + R（tremble_perfR_i3）：出源码包（两版 docc），再对 w8t 十件跑五道门禁
source /Users/tremblewang/Code/work/vllm/.q397/tc/R/i3/env.sh
cd $W; date > $O/wheel.out
make wheel-src TOOLCHAIN=$TOOLCHAIN PY=$PY > $O/wheel.log 2>&1; echo wheel_rc=$? >> $O/wheel.out
grep -E "^BUILD|^BUNDLE" $O/wheel.log >> $O/wheel.out
K="$(for m in 1 2 4 8 16; do echo -n "moe_gu_w8t_r${m}_t10_k4096_i64 moe_dn_w8t_r${m}_t10_k1024_n256 "; done)"
$PY tools/gates/run.py --no-build --gates ref,elf,audit,guard,mutate --kernels $K --out $O/gates5 > $O/gates5.log 2>&1; echo rc=$? >> $O/wheel.out
grep '^GATE' $O/gates5.log >> $O/wheel.out; date >> $O/wheel.out
