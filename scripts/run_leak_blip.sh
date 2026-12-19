#!/bin/bash
# Layout-sensitivity experiment (Definition 4.1) and the noise floor, for the
# BLIP-Diffusion based methods.  The leakage subset is the first 10 content x first 10
# style images of the test set (100 pairs); every pair is run with the original
# reference (already produced by the main table) and with two independent patch
# permutations of the reference.
set -u
cd /root/autodl-tmp/TOPS_code_v2
PY=/root/miniconda3/bin/python
BENCH=/root/autodl-tmp/bench
OUT=/root/autodl-tmp/out/leak
LAT=/root/autodl-tmp/latents
MODEL=/root/autodl-tmp/models/blipdiffusion
LOG=/root/autodl-tmp/logs
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p "$OUT" "$LAT" "$LOG"

for k in 1 2; do
  $PY run_stage.py --name "leak_ours_perm$k" --note "100 pairs, permuted reference" \
    --log "$LOG/leak_ours_perm$k.log" -- \
    $PY run_batch.py --pairs "$BENCH/pairs_leak_perm$k.csv" --out_dir "$OUT/ours_perm$k" \
      --model_dir "$MODEL" --latents_dir "$LAT" --num_prototypes 32 --quant_mode kmeans \
      --beta 0.6 --blocks 4-11

  $PY run_stage.py --name "leak_noquant_perm$k" --note "100 pairs, permuted reference" \
    --log "$LOG/leak_noquant_perm$k.log" -- \
    $PY run_batch.py --pairs "$BENCH/pairs_leak_perm$k.csv" --out_dir "$OUT/noquant_perm$k" \
      --model_dir "$MODEL" --latents_dir "$LAT" --num_prototypes 32 --quant_mode none \
      --beta 0.6 --blocks 4-11
done

# noise floor: identical reference, two different seeds of the random initialisation of
# the prototype operator.  The deterministic farthest-point initialisation used for all
# reported runs has no seed, so the floor is measured with the seeded random
# initialisation, which is the only stochastic choice inside the operator.
for s in 0 1; do
  $PY run_stage.py --name "noise_ours_seed$s" --note "100 pairs, kmeans_rand seed $s" \
    --log "$LOG/noise_ours_seed$s.log" -- \
    $PY run_batch.py --pairs "$BENCH/pairs_leak_orig.csv" --out_dir "$OUT/noise_seed$s" \
      --model_dir "$MODEL" --latents_dir "$LAT" --num_prototypes 32 \
      --quant_mode kmeans_rand --seed "$s" --beta 0.6 --blocks 4-11
done

echo "LEAK_BLIP_DONE"
