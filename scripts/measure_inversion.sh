#!/bin/bash
exec > >(tee -a /root/autodl-tmp/logs/measure.log) 2>&1
# Measure the reference-inversion cost of every diffusion method on an idle GPU.
# Fresh caches are used so that the inversion is actually computed and not loaded.
set -u
cd /root/autodl-tmp/TOPS_code_v2
PY=/root/miniconda3/bin/python
BENCH=/root/autodl-tmp/bench
OUT=/root/autodl-tmp/out/measure
LOG=/root/autodl-tmp/logs
BLIP=/root/autodl-tmp/models/blipdiffusion
SD=/root/autodl-tmp/models/stable-diffusion-v1-5
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p "$OUT" "$LOG"

head -4 "$BENCH/pairs_main.csv" > "$BENCH/pairs_measure3.csv"

echo "########## BLIP-Diffusion inversion (3 pairs, fresh cache) ##########"
$PY run_batch.py --pairs "$BENCH/pairs_measure3.csv" --out_dir "$OUT/blip" \
  --model_dir "$BLIP" --latents_dir "$OUT/latents_blip" --num_prototypes 32 \
  --quant_mode kmeans --beta 0.6 --blocks 4-11 --overwrite

echo "########## Z* inversion (3 pairs, fresh cache) ##########"
$PY run_zstar.py --pairs "$BENCH/pairs_measure3.csv" --out_dir "$OUT/zstar" \
  --model_dir "$SD" --cache_dir "$OUT/zstar_cache" --overwrite

echo "MEASURE_DONE"
