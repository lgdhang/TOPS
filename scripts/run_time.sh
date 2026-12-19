#!/bin/bash
# Dedicated timing pass.  Must run on an otherwise idle GPU: every other stream must
# have finished.  Uses the first 20 pairs of the main set and the shared inversion
# cache, so the reported generation time excludes the one-off reference inversion
# (reported separately from the inversion_time field of the cache).
set -u
PY=/root/miniconda3/bin/python
CODE=/root/autodl-tmp/TOPS_code_v2
BENCH=/root/autodl-tmp/bench
OUT=/root/autodl-tmp/out
LOG=/root/autodl-tmp/logs
BLIP=/root/autodl-tmp/models/blipdiffusion
SD=/root/autodl-tmp/models/stable-diffusion-v1-5
LAT=/root/autodl-tmp/latents

head -21 "$BENCH/pairs_main.csv" > "$BENCH/pairs_time20.csv"

run () {  # name, command...
  local name=$1; shift
  $PY $CODE/run_stage.py --name "time_$name" --note "20 pairs, idle GPU" \
      --log "$LOG/time_$name.log" -- "$@"
}

run ours $PY $CODE/run_batch.py --pairs "$BENCH/pairs_time20.csv" \
    --out_dir "$OUT/time/ours" --model_dir $BLIP --latents_dir $LAT \
    --num_prototypes 32 --quant_mode kmeans --beta 0.6 --blocks 4-11 --overwrite
run noquant $PY $CODE/run_batch.py --pairs "$BENCH/pairs_time20.csv" \
    --out_dir "$OUT/time/noquant" --model_dir $BLIP --latents_dir $LAT \
    --num_prototypes 32 --quant_mode none --beta 0.6 --blocks 4-11 --overwrite
run diffusest $PY $CODE/run_diffusest.py --pairs "$BENCH/pairs_time20.csv" \
    --out_dir "$OUT/time/diffusest" --model_dir $BLIP --latents_dir $LAT \
    --alpha 0.8 --overwrite
run styleid $PY $CODE/run_styleid.py --pairs "$BENCH/pairs_time20.csv" \
    --out_dir "$OUT/time/styleid" --model_dir $SD --overwrite
run zstar $PY $CODE/run_zstar.py --pairs "$BENCH/pairs_time20.csv" \
    --out_dir "$OUT/time/zstar" --model_dir $SD --overwrite
run gatys $PY $CODE/run_gatys.py --pairs "$BENCH/pairs_time20.csv" \
    --out_dir "$OUT/time/gatys" --overwrite

echo TIME_DONE
