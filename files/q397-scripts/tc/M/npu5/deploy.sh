#!/bin/bash
# M 路在 npu5 上的部署（不上板）：site = I2 的 site + dopekern 1b0821a + torch-dope native_gdn（44175df）；代码解到 perf/M/vllm-dope。
# 用法（npu5 上）：bash deploy.sh <上传目录>
set -e
U=$1
Q=$HOME/workspace/qwen397b; M=$Q/perf/M; D=/data/ssd1t/tremble-qwen397b/perf/M
. $Q/activate.sh
mkdir -p $D $M
if [ ! -d $D/site ]; then
  cp -a /data/ssd1t/tremble-qwen397b/perf/I2/site $D/site
  mv $D/site/dopekern $D/site/dopekern.I2
  mv $D/site/dopekern-0.1.0+gbaafd2d.dist-info $D/site/dopekern-dist.I2
  mkdir -p $D/whl && python -m pip install -q --no-deps --target $D/whl $U/dopekern-0.1.0+g1b0821a-py3-none-manylinux_2_34_x86_64.whl
  mv $D/whl/dopekern $D/whl/dopekern-0.1.0+g1b0821a.dist-info $D/site/
  echo "I2 原 native_gdn md5: $(md5sum $D/site/torch_dope/native_gdn.py)"
  cp $U/native_gdn.py $D/site/torch_dope/native_gdn.py
  { echo "dopekern dopekern-0.1.0+g1b0821a（tremble_perfM = integ2 baafd2d + gdn 验证一步两件 f4cb3b1、1b0821a）"
    echo "torch-dope tremble_perfM 44175df（integ2 5a8eaf6 + native_gdn conv_spec/rec_spec）；其余同 I2"
    sed -n 3,9p /data/ssd1t/tremble-qwen397b/perf/I2/site/VERSIONS; } > $D/site/VERSIONS
fi
mkdir -p $M/vllm-dope && tar -xzf $U/vd-M.tgz -C $M/vllm-dope && cp $U/COMMIT $M/vllm-dope/COMMIT
cp $U/drive_M.py $U/cmp_M.py $U/dig_M.py $U/m1.sh $M/ && chmod +x $M/m1.sh
cd $M/vllm-dope && PYTHONPATH=$D/site:$M/vllm-dope python -c "import dopekern, torch_dope.dopekern as tk, torch_dope.native_gdn as g, vllm_dope.mtp; print(dopekern.__file__, tk.arity('gdn_rec_sp_hv4_hk1'), tk.arity('gdn_conv_sp_c768'), hasattr(g, 'rec_spec'))"
cat $D/site/VERSIONS; cat $M/vllm-dope/COMMIT
