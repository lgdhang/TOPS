#!/bin/bash
# Anchoring-factor sweep of our method on the 50-pair validation subset.
#
# Purpose: the DiffuseST injection-step ratio alpha and our anchoring factor beta both
# trade stylization strength against content fidelity.  The alpha grid of DiffuseST is
# already measured on exactly these 50 pairs, so the beta grid measured here gives the
# content--style trade-off curve of our method on the same data, which is what allows the
# two methods to be compared at equal stylization strength instead of at a single
# operating point.
#
# beta = 0.6 is not run again: it is the configuration of the prototype-count sweep
# (nsweep_N32_s0) on the same pairs and the same seed.
set -u
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /root/autodl-tmp/TOPS_code_v2
PY=/root/miniconda3/bin/python
BENCH=/root/autodl-tmp/bench
OUT=/root/autodl-tmp/out/tune
LAT=/root/autodl-tmp/latents
BLIP=/root/autodl-tmp/models/blipdiffusion
LOG=/root/autodl-tmp/logs
mkdir -p "$OUT"

for B in 0.2 0.4 0.8 1.0; do
  $PY run_stage.py --name "tune_ours_beta$B" --note "50 val pairs, beta=$B" \
    --log "$LOG/tune_ours_beta$B.log" -- \
    $PY run_batch.py --pairs "$BENCH/pairs_val.csv" --out_dir "$OUT/ours_beta$B" \
      --model_dir "$BLIP" --latents_dir "$LAT" --num_prototypes 32 --quant_mode kmeans \
      --beta "$B" --blocks 4-11 --seed 0
done
echo "BETA_SWEEP_VAL_DONE"
