#!/bin/bash
# Everything that is not part of the BLIP-Diffusion stream, run sequentially after it.
set -u
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
cd /root/autodl-tmp/TOPS_code_v2
PY=/root/miniconda3/bin/python
BENCH=/root/autodl-tmp/bench
OUT=/root/autodl-tmp/out
LAT=/root/autodl-tmp/latents
BLIP=/root/autodl-tmp/models/blipdiffusion
SD=/root/autodl-tmp/models/stable-diffusion-v1-5
LOG=/root/autodl-tmp/logs
ALPHA=$(cat /root/alpha.txt 2>/dev/null || echo 0.4)
echo "[info] running concurrently with the BLIP stream (the GPU has enough memory)"
mkdir -p "$OUT" "$LAT" "$LOG"

echo "########## 5. DiffuseST main table (alpha=$ALPHA, 500 pairs) ##########"
$PY run_stage.py --name main_diffusest --note "500 pairs, alpha=$ALPHA" \
  --log "$LOG/main_diffusest.log" -- \
  $PY run_diffusest.py --pairs "$BENCH/pairs_main.csv" --out_dir "$OUT/main/diffusest" \
    --model_dir "$BLIP" --latents_dir "$LAT" --alpha "$ALPHA"

echo "########## 6. StyleID main table (500 pairs) ##########"
$PY run_stage.py --name main_styleid --note "500 pairs, official defaults" \
  --log "$LOG/main_styleid.log" -- \
  $PY run_styleid.py --pairs "$BENCH/pairs_main.csv" --out_dir "$OUT/main/styleid" \
    --model_dir "$SD"

echo "########## 7. Z* main table (500 pairs) ##########"
$PY run_stage.py --name main_zstar --note "500 pairs, official defaults" \
  --log "$LOG/main_zstar.log" -- \
  $PY run_zstar.py --pairs "$BENCH/pairs_main.csv" --out_dir "$OUT/main/zstar" \
    --model_dir "$SD"

echo "########## 8. Gatys main table (500 pairs) ##########"
$PY run_stage.py --name main_gatys --note "500 pairs, 300 Adam steps" \
  --log "$LOG/main_gatys.log" -- \
  $PY run_gatys.py --pairs "$BENCH/pairs_main.csv" --out_dir "$OUT/main/gatys" \
    --steps 300

echo "########## 9. style interpolation (4 pairs x 5 alpha) ##########"
for A in 1.0 0.75 0.5 0.25 0.0; do
  $PY run_stage.py --name "interp_a$A" --note "4 pairs, two references" \
    --log "$LOG/interp_a$A.log" -- \
    $PY run_batch.py --pairs "$BENCH/pairs_interp.csv" --out_dir "$OUT/interp/a$A" \
      --model_dir "$BLIP" --latents_dir "$LAT" --num_prototypes 32 --quant_mode kmeans \
      --beta 0.6 --blocks 4-11 --interp_alpha "$A"
done

echo "########## 10. attention diagnostics (heatmaps) ##########"
head -2 "$BENCH/pairs_main.csv" > "$BENCH/pairs_hm.csv"
for V in "ours kmeans" "noquant none"; do
  set -- $V
  $PY run_stage.py --name "heatmap_$1" --note "1 pair, heatmaps" \
    --log "$LOG/heatmap_$1.log" -- \
    $PY run_batch.py --pairs "$BENCH/pairs_hm.csv" --out_dir "$OUT/hm/$1" \
      --model_dir "$BLIP" --latents_dir "$LAT" --num_prototypes 32 --quant_mode "$2" \
      --beta 0.6 --blocks 4-11 --save_heatmap --heatmap_dir "$OUT/hm/$1" --tag "$1"
done

echo "########## 11. dedicated timing pass (20 pairs, otherwise idle GPU) ##########"
echo "[wait] BLIP stream must be finished before the timing pass"
while ! grep -q ALL_BLIP_STAGES_DONE "$LOG/all_blip.log" 2>/dev/null; do sleep 60; done
head -21 "$BENCH/pairs_main.csv" > "$BENCH/pairs_time20.csv"
$PY run_stage.py --name time_ours --note "20 pairs" --log "$LOG/time_ours.log" -- \
  $PY run_batch.py --pairs "$BENCH/pairs_time20.csv" --out_dir "$OUT/time/ours" \
    --model_dir "$BLIP" --latents_dir "$LAT" --num_prototypes 32 --quant_mode kmeans \
    --beta 0.6 --blocks 4-11 --overwrite
$PY run_stage.py --name time_noquant --note "20 pairs" --log "$LOG/time_noquant.log" -- \
  $PY run_batch.py --pairs "$BENCH/pairs_time20.csv" --out_dir "$OUT/time/noquant" \
    --model_dir "$BLIP" --latents_dir "$LAT" --num_prototypes 32 --quant_mode none \
    --beta 0.6 --blocks 4-11 --overwrite
$PY run_stage.py --name time_diffusest --note "20 pairs" --log "$LOG/time_diffusest.log" -- \
  $PY run_diffusest.py --pairs "$BENCH/pairs_time20.csv" --out_dir "$OUT/time/diffusest" \
    --model_dir "$BLIP" --latents_dir "$LAT" --alpha "$ALPHA" --overwrite
$PY run_stage.py --name time_styleid --note "20 pairs" --log "$LOG/time_styleid.log" -- \
  $PY run_styleid.py --pairs "$BENCH/pairs_time20.csv" --out_dir "$OUT/time/styleid" \
    --model_dir "$SD" --overwrite
$PY run_stage.py --name time_zstar --note "20 pairs" --log "$LOG/time_zstar.log" -- \
  $PY run_zstar.py --pairs "$BENCH/pairs_time20.csv" --out_dir "$OUT/time/zstar" \
    --model_dir "$SD" --overwrite
$PY run_stage.py --name time_gatys --note "20 pairs" --log "$LOG/time_gatys.log" -- \
  $PY run_gatys.py --pairs "$BENCH/pairs_time20.csv" --out_dir "$OUT/time/gatys" \
    --steps 300 --overwrite

echo "ALL_REST_STAGES_DONE"
