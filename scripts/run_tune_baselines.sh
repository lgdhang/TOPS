#!/bin/bash
# Baseline hyper-parameter tuning on the 50-pair validation subset.
set -u
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
cd /root/autodl-tmp/TOPS_code_v2
PY=/root/miniconda3/bin/python
BENCH=/root/autodl-tmp/bench
OUT=/root/autodl-tmp/out
SD=/root/autodl-tmp/models/stable-diffusion-v1-5
LOG=/root/autodl-tmp/logs

echo "########## StyleID attention temperature tau ##########"
for TAU in 1.0 1.25 2.0; do
  $PY run_stage.py --name "tune_styleid_tau$TAU" --note "50 val pairs" \
    --log "$LOG/tune_styleid_tau$TAU.log" -- \
    $PY run_styleid.py --pairs "$BENCH/pairs_val.csv" \
      --out_dir "$OUT/tune/styleid_tau$TAU" --model_dir "$SD" --tau "$TAU"
done

echo "########## Z* reweighting start step ##########"
for SS in 2 10 15; do
  $PY run_stage.py --name "tune_zstar_ss$SS" --note "50 val pairs" \
    --log "$LOG/tune_zstar_ss$SS.log" -- \
    $PY run_zstar.py --pairs "$BENCH/pairs_val.csv" \
      --out_dir "$OUT/tune/zstar_ss$SS" --model_dir "$SD" --start_step "$SS"
done

echo "ALL_TUNE_BASELINES_DONE"
