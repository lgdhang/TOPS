#!/bin/bash
# Main table, BLIP-Diffusion based methods, 500 pairs.
set -u
cd /root/autodl-tmp/TOPS_code_v2
PY=/root/miniconda3/bin/python
BENCH=/root/autodl-tmp/bench
OUT=/root/autodl-tmp/out/main
LAT=/root/autodl-tmp/latents
MODEL=/root/autodl-tmp/models/blipdiffusion
LOG=/root/autodl-tmp/logs
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p "$OUT" "$LAT" "$LOG"

head -201 "$BENCH/pairs_main.csv" > "$BENCH/pairs_sub200.csv"
head -101 "$BENCH/pairs_main.csv" > "$BENCH/pairs_sub100.csv"

$PY run_stage.py --name main_ours --note "500 pairs, N=32, beta=0.6" \
  --log "$LOG/main_ours.log" -- \
  $PY run_batch.py --pairs "$BENCH/pairs_main.csv" --out_dir "$OUT/ours" \
    --model_dir "$MODEL" --latents_dir "$LAT" --num_prototypes 32 --quant_mode kmeans \
    --beta 0.6 --blocks 4-11

$PY run_stage.py --name main_ours_noquant --note "500 pairs, quant_mode=none" \
  --log "$LOG/main_ours_noquant.log" -- \
  $PY run_batch.py --pairs "$BENCH/pairs_main.csv" --out_dir "$OUT/ours_noquant" \
    --model_dir "$MODEL" --latents_dir "$LAT" --num_prototypes 32 --quant_mode none \
    --beta 0.6 --blocks 4-11

echo "MAIN_BLIP_DONE"
