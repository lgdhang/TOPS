#!/bin/bash
# Evaluate the content--style trade-off of the two methods on the same 100 pairs.
#
# Our anchoring factor beta and the DiffuseST injection-step ratio alpha are the two
# parameters that move a method along its content--style trade-off curve.  Both grids are
# evaluated here on exactly the same 100 pairs (pairs_sub100, a subset of the 500-pair
# test set), against the same held-out pool of 100 style images, so the two curves are
# directly comparable.  beta = 0.6 and alpha = 0.8 are read from the ablation and the
# main-table outputs, which contain all 100 pairs of the subset.
set -u
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
cd /root/autodl-tmp/TOPS_code_v2
PY=/root/miniconda3/bin/python
BENCH=/root/autodl-tmp/bench
OUT=/root/autodl-tmp/out
MET=/root/autodl-tmp/metrics
CKPT=/root/autodl-tmp/eval/checkpoints/art_inception.pth

ev () {  # method name, output directory
  $PY eval_metrics.py --pairs "$BENCH/pairs_sub100.csv" --out_dir "$2" --method "$1" \
    --art_ckpt "$CKPT" --style_pool "$BENCH/style_pool" \
    --exclude_pairs "$BENCH/pairs_main.csv" --pool_cache "$MET/pool_cache_v2" \
    --csv_out "$MET/$1.csv" --json_out "$MET/$1.json" > "$MET/$1.log" 2>&1
  echo "evaluated $1: $(ls $2 | wc -l) images"
}

for B in 0.2 0.4 0.8 1.0; do
  ev "trade_ours_beta$B" "$OUT/abl/beta$B"
done
ev "trade_ours_beta0.6" "$OUT/abl/full"

for A in 0.4 0.6 1.0; do
  ev "trade_diffusest_a$A" "$OUT/tune/trade_diffusest_a$A"
done
ev "trade_diffusest_a0.8" "$OUT/main/diffusest"

echo "TRADEOFF_EVAL_DONE"
