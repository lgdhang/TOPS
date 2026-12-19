#!/bin/bash
# Quantitative summary of the style-interpolation grid (supplementary Table S8).
set -u
cd /root/autodl-tmp/TOPS_code_v2
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
/root/miniconda3/bin/python eval_interp.py \
  --pairs /root/autodl-tmp/bench/pairs_interp.csv \
  --root /root/autodl-tmp/out/interp \
  --genres impressionism,post_impressionism,expressionism,abstract_expressionism,surrealism \
  --art_ckpt /root/autodl-tmp/eval/checkpoints/art_inception.pth \
  --csv_out /root/autodl-tmp/metrics/interp.csv \
  --json_out /root/autodl-tmp/metrics/interp.json
echo "EVAL_INTERP_DONE"
