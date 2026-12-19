#!/bin/bash
# DiffuseST content-constraint weight search on the 50-pair validation subset.
set -u
cd /root/autodl-tmp/TOPS_code_v2
PY=/root/miniconda3/bin/python
BENCH=/root/autodl-tmp/bench
OUT=/root/autodl-tmp/out/tune
LAT=/root/autodl-tmp/latents
MODEL=/root/autodl-tmp/models/blipdiffusion
LOG=/root/autodl-tmp/logs
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p "$OUT" "$LAT" "$LOG"

head -21 "$BENCH/pairs_val.csv" > "$BENCH/pairs_val20.csv"

for A in 0.1 0.2 0.4 0.6 0.8 1.0; do
  $PY run_stage.py --name "tune_diffusest_a$A" --note "50 val pairs" \
    --log "$LOG/tune_diffusest_a$A.log" -- \
    $PY run_diffusest.py --pairs "$BENCH/pairs_val.csv" \
      --out_dir "$OUT/diffusest_a$A" --model_dir "$MODEL" --latents_dir "$LAT" --alpha "$A"
done

echo "TUNE_DIFFUSEST_DONE"
