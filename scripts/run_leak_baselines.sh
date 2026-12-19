#!/bin/bash
# Layout sensitivity of the baselines on the 100-pair leakage subset (two permutations).
# The run with the original reference is already part of the main table, because the
# leakage subset is the first 10 content x first 10 style images of the test set.
set -u
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
cd /root/autodl-tmp/TOPS_code_v2
PY=/root/miniconda3/bin/python
BENCH=/root/autodl-tmp/bench
OUT=/root/autodl-tmp/out/leak
LAT=/root/autodl-tmp/latents
BLIP=/root/autodl-tmp/models/blipdiffusion
SD=/root/autodl-tmp/models/stable-diffusion-v1-5
LOG=/root/autodl-tmp/logs
ALPHA=$(cat /root/alpha.txt 2>/dev/null || echo 0.8)
mkdir -p "$OUT" "$LAT" "$LOG"

for k in 1 2; do
  $PY run_stage.py --name "leak_diffusest_perm$k" --note "100 pairs, permuted reference" \
    --log "$LOG/leak_diffusest_perm$k.log" -- \
    $PY run_diffusest.py --pairs "$BENCH/pairs_leak_perm$k.csv" \
      --out_dir "$OUT/diffusest_perm$k" --model_dir "$BLIP" --latents_dir "$LAT" \
      --alpha "$ALPHA"

  $PY run_stage.py --name "leak_styleid_perm$k" --note "100 pairs, permuted reference" \
    --log "$LOG/leak_styleid_perm$k.log" -- \
    $PY run_styleid.py --pairs "$BENCH/pairs_leak_perm$k.csv" \
      --out_dir "$OUT/styleid_perm$k" --model_dir "$SD"

  $PY run_stage.py --name "leak_zstar_perm$k" --note "100 pairs, permuted reference" \
    --log "$LOG/leak_zstar_perm$k.log" -- \
    $PY run_zstar.py --pairs "$BENCH/pairs_leak_perm$k.csv" \
      --out_dir "$OUT/zstar_perm$k" --model_dir "$SD"

  $PY run_stage.py --name "leak_gatys_perm$k" --note "100 pairs, permuted reference" \
    --log "$LOG/leak_gatys_perm$k.log" -- \
    $PY run_gatys.py --pairs "$BENCH/pairs_leak_perm$k.csv" \
      --out_dir "$OUT/gatys_perm$k" --steps 300
done

echo "LEAK_BASELINES_DONE"
