#!/bin/bash
# Content--style trade-off on the full 500-pair test set.
#
# The first version of this analysis used the first 100 pairs of the test set, which
# contains only five content images; the absolute ArtFID of that subset is inflated by the
# small sample and its ranking of the operating points differs from the main table.  This
# pass repeats the sweep on the 500 pairs of the main table, so that the trade-off table
# and Table 1 are computed on the same pairs and are directly comparable.
#
# The four operating points of the main table are reused, so only 12 configurations have
# to be generated.  They are generated in decreasing order of importance, and a
# configuration that is not complete when the evaluation starts is skipped, so that the
# table always contains complete curves rather than a partially generated one.
set -u
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
PY=/root/miniconda3/bin/python
CODE=/root/autodl-tmp/TOPS_code_v2
BENCH=/root/autodl-tmp/bench
OUT=/root/autodl-tmp/out
MET=/root/autodl-tmp/metrics
LOG=/root/autodl-tmp/logs
CKPT=/root/autodl-tmp/eval/checkpoints/art_inception.pth
POOL_NPZ=$MET/pool_cache_v2/style_pool_100.npz
BLIP=/root/autodl-tmp/models/blipdiffusion
SD=/root/autodl-tmp/models/stable-diffusion-v1-5
LAT=/root/autodl-tmp/latents
cd "$CODE"

gen () {  # name, command...
  local name=$1; shift
  $PY run_stage.py --name "t500_$name" --note "500 pairs, trade-off sweep" \
      --log "$LOG/t500_$name.log" -- "$@"
  echo "[gen] $name exit=$? $(date +%H:%M)"
}

gen "ours_beta0.2" $PY run_batch.py --pairs "$BENCH/pairs_main.csv" \
    --out_dir "$OUT/trade500/ours_beta0.2" --model_dir $BLIP --latents_dir $LAT \
    --num_prototypes 32 --quant_mode kmeans --beta 0.2 --blocks 4-11
gen "noquant_beta0.2" $PY run_batch.py --pairs "$BENCH/pairs_main.csv" \
    --out_dir "$OUT/trade500/noquant_beta0.2" --model_dir $BLIP --latents_dir $LAT \
    --num_prototypes 32 --quant_mode none --beta 0.2 --blocks 4-11
gen "diffusest_a0.4" $PY run_diffusest.py --pairs "$BENCH/pairs_main.csv" \
    --out_dir "$OUT/trade500/diffusest_a0.4" --model_dir $BLIP --latents_dir $LAT --alpha 0.4
gen "styleid_tau1.0" $PY run_styleid.py --pairs "$BENCH/pairs_main.csv" \
    --out_dir "$OUT/trade500/styleid_tau1.0" --model_dir $SD --tau 1.0
gen "ours_beta1.0" $PY run_batch.py --pairs "$BENCH/pairs_main.csv" \
    --out_dir "$OUT/trade500/ours_beta1.0" --model_dir $BLIP --latents_dir $LAT \
    --num_prototypes 32 --quant_mode kmeans --beta 1.0 --blocks 4-11
gen "noquant_beta1.0" $PY run_batch.py --pairs "$BENCH/pairs_main.csv" \
    --out_dir "$OUT/trade500/noquant_beta1.0" --model_dir $BLIP --latents_dir $LAT \
    --num_prototypes 32 --quant_mode none --beta 1.0 --blocks 4-11
gen "diffusest_a1.0" $PY run_diffusest.py --pairs "$BENCH/pairs_main.csv" \
    --out_dir "$OUT/trade500/diffusest_a1.0" --model_dir $BLIP --latents_dir $LAT --alpha 1.0
gen "ours_beta0.4" $PY run_batch.py --pairs "$BENCH/pairs_main.csv" \
    --out_dir "$OUT/trade500/ours_beta0.4" --model_dir $BLIP --latents_dir $LAT \
    --num_prototypes 32 --quant_mode kmeans --beta 0.4 --blocks 4-11
gen "noquant_beta0.4" $PY run_batch.py --pairs "$BENCH/pairs_main.csv" \
    --out_dir "$OUT/trade500/noquant_beta0.4" --model_dir $BLIP --latents_dir $LAT \
    --num_prototypes 32 --quant_mode none --beta 0.4 --blocks 4-11
gen "ours_beta0.8" $PY run_batch.py --pairs "$BENCH/pairs_main.csv" \
    --out_dir "$OUT/trade500/ours_beta0.8" --model_dir $BLIP --latents_dir $LAT \
    --num_prototypes 32 --quant_mode kmeans --beta 0.8 --blocks 4-11
gen "noquant_beta0.8" $PY run_batch.py --pairs "$BENCH/pairs_main.csv" \
    --out_dir "$OUT/trade500/noquant_beta0.8" --model_dir $BLIP --latents_dir $LAT \
    --num_prototypes 32 --quant_mode none --beta 0.8 --blocks 4-11
gen "diffusest_a0.6" $PY run_diffusest.py --pairs "$BENCH/pairs_main.csv" \
    --out_dir "$OUT/trade500/diffusest_a0.6" --model_dir $BLIP --latents_dir $LAT --alpha 0.6
gen "diffusest_a0.1" $PY run_diffusest.py --pairs "$BENCH/pairs_main.csv" \
    --out_dir "$OUT/trade500/diffusest_a0.1" --model_dir $BLIP --latents_dir $LAT --alpha 0.1
gen "diffusest_a0.9" $PY run_diffusest.py --pairs "$BENCH/pairs_main.csv" \
    --out_dir "$OUT/trade500/diffusest_a0.9" --model_dir $BLIP --latents_dir $LAT --alpha 0.9
gen "diffusest_a0.95" $PY run_diffusest.py --pairs "$BENCH/pairs_main.csv" \
    --out_dir "$OUT/trade500/diffusest_a0.95" --model_dir $BLIP --latents_dir $LAT --alpha 0.95
echo "TRADE500_GEN_DONE $(date +%H:%M)"

complete () {  # dir -> 0 when the directory holds the 500 results
  local n
  n=$(ls "$1" 2>/dev/null | grep -c -E '\.(png|jpg|jpeg)$')
  [ "$n" -ge 500 ]
}

ev () {  # tag, dir
  local tag="$1" dir="$2"
  if [ -f "$MET/$tag.json" ]; then echo "[skip] $tag"; return; fi
  if ! complete "$dir"; then echo "[incomplete] $tag"; return; fi
  $PY eval_metrics.py --pairs "$BENCH/pairs_main.csv" --out_dir "$dir" --method "$tag" \
    --art_ckpt "$CKPT" --style_pool "$BENCH/style_pool" \
    --exclude_pairs "$BENCH/pairs_union.csv" --pool_cache "$MET/pool_cache_v2" \
    --csv_out "$MET/$tag.csv" --json_out "$MET/$tag.json" > "$MET/$tag.log" 2>&1
  echo "[done] $tag pool=$($PY -c "import json;print(json.load(open('$MET/$tag.json'))['n_ref_style_pool'])")"
}

ARGS=""
add () {  # tag, dir
  if complete "$2"; then ARGS="$ARGS --method $1=$2"; else echo "[drop] $1"; fi
}

for B in 0.2 0.4 0.6 0.8 1.0; do
  D="$OUT/trade500/ours_beta$B"; [ "$B" = "0.6" ] && D="$OUT/main/ours"
  ev "t500_ours_beta$B" "$D"; add "t500_ours_beta$B" "$D"
done
for B in 0.2 0.4 0.6 0.8 1.0; do
  D="$OUT/trade500/noquant_beta$B"; [ "$B" = "0.6" ] && D="$OUT/main/ours_noquant"
  ev "t500_noquant_beta$B" "$D"; add "t500_noquant_beta$B" "$D"
done
for A in 0.1 0.4 0.6 0.8 0.9 0.95 1.0; do
  D="$OUT/trade500/diffusest_a$A"; [ "$A" = "0.8" ] && D="$OUT/main/diffusest"
  ev "t500_diffusest_a$A" "$D"; add "t500_diffusest_a$A" "$D"
done
for T in 1.0 2.0; do
  D="$OUT/trade500/styleid_tau$T"; [ "$T" = "2.0" ] && D="$OUT/main/styleid"
  ev "t500_styleid_tau$T" "$D"; add "t500_styleid_tau$T" "$D"
done
echo "TRADE500_EVAL_DONE $(date +%H:%M)"

$PY eval_bootstrap.py --pairs "$BENCH/pairs_main.csv" $ARGS \
  --art_ckpt "$CKPT" --pool_npz "$POOL_NPZ" --csv_dir "$MET" \
  --n_boot 300 --json_out "$MET/bootstrap_trade500.json" > "$MET/bootstrap_trade500.log" 2>&1
echo "bootstrap trade500 exit=$? $(date +%H:%M)"

$PY make_tradeoff_main.py --metrics "$MET" --boot "$MET/bootstrap_trade500.json" \
  --tex_out /root/autodl-tmp/supp/tradeoff.tex --fig_out /root/autodl-tmp/fig/tradeoff.pdf
echo TRADE500_DONE
