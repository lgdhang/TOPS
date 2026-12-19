#!/bin/bash
# Stage 3: ablations and same-budget controls on the first 100 pairs of the test set
# (5 content x 20 style images).  The layout-sensitivity column of the same-budget
# table is measured on the first 50 pairs of the leakage subset with two permutations.
set -u
cd /root/autodl-tmp/TOPS_code_v2
PY=/root/miniconda3/bin/python
BENCH=/root/autodl-tmp/bench
OUT=/root/autodl-tmp/out/abl
LAT=/root/autodl-tmp/latents
MODEL=/root/autodl-tmp/models/blipdiffusion
LOG=/root/autodl-tmp/logs
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p "$OUT" "$LAT" "$LOG"

head -51 "$BENCH/pairs_leak_orig.csv"   > "$BENCH/pairs_leak50_orig.csv"
head -51 "$BENCH/pairs_leak_perm1.csv"  > "$BENCH/pairs_leak50_perm1.csv"
head -51 "$BENCH/pairs_leak_perm2.csv"  > "$BENCH/pairs_leak50_perm2.csv"

run () {  # name, extra args...
  name="$1"; shift
  $PY run_stage.py --name "abl_$name" --note "100 pairs" --log "$LOG/abl_$name.log" -- \
    $PY run_batch.py --pairs "$BENCH/pairs_sub100.csv" --out_dir "$OUT/$name" \
      --model_dir "$MODEL" --latents_dir "$LAT" "$@"
}

run full            --num_prototypes 32 --quant_mode kmeans --beta 0.6 --blocks 4-11
run noquant         --num_prototypes 32 --quant_mode none   --beta 0.6 --blocks 4-11
run no_rgsa         --num_prototypes 32 --quant_mode kmeans --beta 0.6 --blocks 4-11 --no_rgsa
run no_conv         --num_prototypes 32 --quant_mode kmeans --beta 0.6 --blocks 4-11 --no_conv_inject
run noquant_no_rgsa --num_prototypes 32 --quant_mode none   --beta 0.6 --blocks 4-11 --no_rgsa

# same-budget token-reduction controls
run budget_random   --num_prototypes 32 --quant_mode random --beta 0.6 --blocks 4-11
run budget_pool     --num_prototypes 32 --quant_mode pool   --beta 0.6 --blocks 4-11

# prototype count
for N in 4 8 16 64; do
  run "N$N" --num_prototypes "$N" --quant_mode kmeans --beta 0.6 --blocks 4-11
done

# anchoring factor
for B in 0.2 0.4 0.8 1.0; do
  run "beta$B" --num_prototypes 32 --quant_mode kmeans --beta "$B" --blocks 4-11
done

# injected decoder stages (low = up_blocks[1], mid = up_blocks[2], high = up_blocks[3])
for L in low mid high; do
  run "layers_$L" --num_prototypes 32 --quant_mode kmeans --beta 0.6 --blocks "$L"
done

# ---- layout sensitivity of the same-budget variants (50 pairs x 2 permutations) ----
leak () {  # name, extra args...
  name="$1"; shift
  for k in 1 2; do
    $PY run_stage.py --name "abl_leak_${name}_perm$k" --note "50 pairs, permuted reference" \
      --log "$LOG/abl_leak_${name}_perm$k.log" -- \
      $PY run_batch.py --pairs "$BENCH/pairs_leak50_perm$k.csv" \
        --out_dir "$OUT/leak_${name}_perm$k" --model_dir "$MODEL" --latents_dir "$LAT" "$@"
  done
}

leak noquant         --num_prototypes 32 --quant_mode none   --beta 0.6 --blocks 4-11
leak noquant_no_rgsa --num_prototypes 32 --quant_mode none   --beta 0.6 --blocks 4-11 --no_rgsa
leak budget_random   --num_prototypes 32 --quant_mode random --beta 0.6 --blocks 4-11
leak budget_pool     --num_prototypes 32 --quant_mode pool   --beta 0.6 --blocks 4-11
leak no_rgsa         --num_prototypes 32 --quant_mode kmeans --beta 0.6 --blocks 4-11 --no_rgsa
leak full            --num_prototypes 32 --quant_mode kmeans --beta 0.6 --blocks 4-11

echo "ABLATION_DONE"
