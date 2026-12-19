#!/bin/bash
# Diagnostic variant of the style interpolation: the two prototype sets are aligned with
# the Hungarian algorithm on the cosine distance between the key centroids, the same
# assignment is applied to the value centroids, and the aligned prototypes are
# interpolated row by row before a single prototype attention is computed.
#
# alpha = 1 and alpha = 0 are not run: with those weights the interpolated prototype set
# is exactly the prototype set of one reference, so the result is identical to the
# default mixture form at the endpoints.
set -u
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /root/autodl-tmp/TOPS_code_v2
PY=/root/miniconda3/bin/python
BENCH=/root/autodl-tmp/bench
OUT=/root/autodl-tmp/out/interp_hungarian
LAT=/root/autodl-tmp/latents
MODEL=/root/autodl-tmp/models/blipdiffusion
LOG=/root/autodl-tmp/logs
mkdir -p "$OUT"

for A in 0.75 0.5 0.25; do
  $PY run_stage.py --name "interp_hung_a$A" --note "4 pairs, hungarian-matched prototypes" \
    --log "$LOG/interp_hung_a$A.log" -- \
    $PY run_batch.py --pairs "$BENCH/pairs_interp.csv" --out_dir "$OUT/a$A" \
      --model_dir "$MODEL" --latents_dir "$LAT" --num_prototypes 32 --quant_mode kmeans \
      --beta 0.6 --blocks 4-11 --interp_alpha "$A" --interp_match hungarian
done
echo "INTERP_HUNG_DONE"
