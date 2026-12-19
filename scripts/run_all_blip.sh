#!/bin/bash
# Everything that only needs BLIP-Diffusion, run sequentially in one stream.
set -u
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
cd /root/autodl-tmp/TOPS_code_v2

echo "########## 1. DiffuseST alpha grid on the validation subset ##########"
bash /root/tune_diffusest.sh

echo "########## 2. main table: ours / ours w/o quant (500 pairs) ##########"
bash /root/run_main_blip.sh

echo "########## 3. layout sensitivity + noise floor ##########"
bash /root/run_leak_blip.sh

echo "########## 4. ablations + same-budget controls ##########"
bash /root/run_ablation.sh

echo "ALL_BLIP_STAGES_DONE"
