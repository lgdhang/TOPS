#!/bin/bash
# Stage 4: robustness of the prototype count N.
#  * 50 validation pairs x 3 sampling seeds for N in {4,8,16,32,64}  -> ArtFID / SSM-C / time
#  * 50 leakage pairs x 2 permutations x 1 seed for the same N      -> layout sensitivity
set -u
cd /root/autodl-tmp/TOPS_code_v2
PY=/root/miniconda3/bin/python
BENCH=/root/autodl-tmp/bench
OUT=/root/autodl-tmp/out/nsweep
LAT=/root/autodl-tmp/latents
MODEL=/root/autodl-tmp/models/blipdiffusion
LOG=/root/autodl-tmp/logs
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p "$OUT" "$LAT" "$LOG"

head -51 "$BENCH/pairs_leak_orig.csv"  > "$BENCH/pairs_leak50_orig.csv"
head -51 "$BENCH/pairs_leak_perm1.csv" > "$BENCH/pairs_leak50_perm1.csv"
head -51 "$BENCH/pairs_leak_perm2.csv" > "$BENCH/pairs_leak50_perm2.csv"

for N in 4 8 16 32 64; do
  for S in 0 1 2; do
    $PY run_stage.py --name "nsweep_N${N}_s${S}" --note "50 val pairs" \
      --log "$LOG/nsweep_N${N}_s${S}.log" -- \
      $PY run_batch.py --pairs "$BENCH/pairs_val.csv" \
        --out_dir "$OUT/N${N}_s${S}" --model_dir "$MODEL" --latents_dir "$LAT" \
        --num_prototypes "$N" --quant_mode kmeans --beta 0.6 --blocks 4-11 --seed "$S"
  done
  $PY run_stage.py --name "nsweep_leak_N${N}_orig" --note "50 leak pairs" \
    --log "$LOG/nsweep_leak_N${N}_orig.log" -- \
    $PY run_batch.py --pairs "$BENCH/pairs_leak50_orig.csv" \
      --out_dir "$OUT/leak_N${N}_orig" --model_dir "$MODEL" --latents_dir "$LAT" \
      --num_prototypes "$N" --quant_mode kmeans --beta 0.6 --blocks 4-11
  for k in 1 2; do
    $PY run_stage.py --name "nsweep_leak_N${N}_perm${k}" --note "50 leak pairs" \
      --log "$LOG/nsweep_leak_N${N}_perm${k}.log" -- \
      $PY run_batch.py --pairs "$BENCH/pairs_leak50_perm${k}.csv" \
        --out_dir "$OUT/leak_N${N}_perm${k}" --model_dir "$MODEL" --latents_dir "$LAT" \
        --num_prototypes "$N" --quant_mode kmeans --beta 0.6 --blocks 4-11
  done
done

echo "NSWEEP_DONE"
