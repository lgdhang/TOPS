#!/bin/bash
# Evaluate the DiffuseST alpha grid on the validation subset (50 pairs).
# The style reference pool is the 100 held-out style images (the 125 pool files minus the
# 20 test styles and the 5 validation styles).
set -u
cd /root/autodl-tmp/TOPS_code_v2
M=/root/autodl-tmp/metrics
mkdir -p "$M"
for A in 0.2 0.4 0.6 0.8 1.0; do
  echo "########## alpha=$A ##########"
  /root/miniconda3/bin/python eval_metrics.py \
    --pairs /root/autodl-tmp/bench/pairs_val.csv \
    --out_dir "/root/autodl-tmp/out/tune/diffusest_a${A}" \
    --method "diffusest_a${A}" \
    --art_ckpt /root/autodl-tmp/eval/checkpoints/art_inception.pth \
    --style_pool /root/autodl-tmp/bench/style_pool \
    --exclude_pairs /root/autodl-tmp/bench/pairs_main.csv \
    --pool_cache /root/autodl-tmp/metrics/pool_cache_v2 \
    --csv_out "$M/tune2_diffusest_a${A}.csv" \
    --json_out "$M/tune2_diffusest_a${A}.json" 2>&1 | tail -22
done
echo "EVAL_TUNE2_DONE"
