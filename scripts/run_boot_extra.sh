#!/bin/bash
# Two bootstrap passes that the first pass did not cover:
#   A. the hard-injection variant against DiffuseST on the 500 test pairs, which is the
#      comparison behind the statement that the architecture matches the strongest
#      baseline in ArtFID;
#   B. the same-budget controls on the 100-pair subset, which is the comparison behind
#      the statement that the aggregation rule matters little.
set -u
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
PY=/root/miniconda3/bin/python
CODE=/root/autodl-tmp/TOPS_code_v2
BENCH=/root/autodl-tmp/bench
OUT=/root/autodl-tmp/out
MET=/root/autodl-tmp/metrics
CKPT=/root/autodl-tmp/eval/checkpoints/art_inception.pth
POOL_NPZ=$MET/pool_cache_v2/style_pool_100.npz
cd "$CODE"

for i in $(seq 1 240); do
  grep -q TRADEOFF2_DONE /root/autodl-tmp/logs/tradeoff2.log && break
  sleep 30
done
echo "[boot-extra] $(date) trade-off job finished"

echo "===== A. hard injection against DiffuseST, 500 pairs, 1000 resamples ====="
$PY eval_bootstrap.py --pairs "$BENCH/pairs_main.csv" \
  --method main_ours_noquant="$OUT/main/ours_noquant" \
  --method main_diffusest="$OUT/main/diffusest" \
  --art_ckpt "$CKPT" --pool_npz "$POOL_NPZ" --csv_dir "$MET" \
  --n_boot 1000 --json_out "$MET/bootstrap_noquant.json" > "$MET/bootstrap_noquant.log" 2>&1
echo "A exit=$?"

echo "===== B. same-budget controls, 100 pairs, 300 resamples ====="
$PY eval_bootstrap.py --pairs "$BENCH/pairs_sub100.csv" \
  --method abl_full="$OUT/abl/full" \
  --method abl_noquant="$OUT/abl/noquant" \
  --method abl_budget_random="$OUT/abl/budget_random" \
  --method abl_budget_pool="$OUT/abl/budget_pool" \
  --art_ckpt "$CKPT" --pool_npz "$POOL_NPZ" --csv_dir "$MET" \
  --n_boot 300 --json_out "$MET/bootstrap_budget.json" > "$MET/bootstrap_budget.log" 2>&1
echo "B exit=$?"
echo BOOT_EXTRA_DONE
