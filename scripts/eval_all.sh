#!/bin/bash
# Evaluate every produced directory.  Resumable: a directory whose summary json already
# exists is skipped.  The style pool is always the same 100 held-out WikiArt images, so
# that every reported FID / ArtFID is computed against the identical reference set.
set -u
cd /root/autodl-tmp/TOPS_code_v2
PY=/root/miniconda3/bin/python
BENCH=/root/autodl-tmp/bench
OUT=/root/autodl-tmp/out
MET=/root/autodl-tmp/metrics
POOL=/root/autodl-tmp/bench/style_pool
CKPT=/root/autodl-tmp/eval/checkpoints/art_inception.pth
CACHE=/root/autodl-tmp/metrics/pool_cache_v2
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p "$MET" "$CACHE"

ev () {  # method, dir, pairs, exclude, tag
  local method="$1" dir="$2" pairs="$3" excl="$4" tag="$5"
  local json="$MET/${tag}.json"
  if [ -f "$json" ]; then echo "[skip] $tag"; return; fi
  if [ ! -d "$dir" ]; then echo "[miss] $dir"; return; fi
  local want have
  want=$(( $(wc -l < "$pairs") - 1 ))
  have=$(ls "$dir" | grep -c -E '\.(png|jpg|jpeg)$')
  if [ "$have" -lt "$want" ]; then echo "[incomplete] $tag ($have/$want)"; return; fi
  echo "[eval] $tag"
  $PY eval_metrics.py --pairs "$pairs" --out_dir "$dir" --method "$method" \
    --art_ckpt "$CKPT" --style_pool "$POOL" --pool_cache "$CACHE" \
    --exclude_pairs "$excl" \
    --csv_out "$MET/${tag}.csv" --json_out "$json" > "$MET/${tag}.log" 2>&1
  echo "[done] $tag exit=$?"
}

echo "########## main table (500 pairs) ##########"
for m in ours ours_noquant diffusest styleid zstar gatys; do
  ev "$m" "$OUT/main/$m" "$BENCH/pairs_main.csv" "$BENCH/pairs_val.csv" "main_$m"
done

echo "########## ablation (100 pairs) ##########"
for d in full noquant no_rgsa no_conv noquant_no_rgsa budget_random budget_pool \
         N4 N8 N16 N64 beta0.2 beta0.4 beta0.8 beta1.0 \
         layers_low layers_mid layers_high; do
  ev "abl_$d" "$OUT/abl/$d" "$BENCH/pairs_sub100.csv" "$BENCH/pairs_val.csv" "abl_$d"
done

echo "########## prototype-count sweep (50 validation pairs) ##########"
for N in 4 8 16 32 64; do
  for S in 0 1 2; do
    ev "nsweep_N${N}_s${S}" "$OUT/nsweep/N${N}_s${S}" "$BENCH/pairs_val.csv" \
       "$BENCH/pairs_main.csv" "nsweep_N${N}_s${S}"
  done
done

echo "########## baseline tuning (50 validation pairs) ##########"
for TAU in 1.0 1.25 2.0; do
  ev "styleid_tau$TAU" "$OUT/tune/styleid_tau$TAU" "$BENCH/pairs_val.csv" \
     "$BENCH/pairs_main.csv" "tune_styleid_tau$TAU"
done
for SS in 2 10 15; do
  ev "zstar_ss$SS" "$OUT/tune/zstar_ss$SS" "$BENCH/pairs_val.csv" \
     "$BENCH/pairs_main.csv" "tune_zstar_ss$SS"
done

echo "ALL_EVAL_DONE"

echo "########## anchoring-factor sweep of our method (50 validation pairs) ##########"
# beta = 0.6 on the validation subset is the configuration of the prototype-count sweep
# (nsweep_N32_s0: same pairs, same seed, same N), so its summary is reused instead of
# being computed twice.
if [ -f "$MET/nsweep_N32_s0.json" ] && [ ! -f "$MET/tune_ours_beta0.6.json" ]; then
  cp "$MET/nsweep_N32_s0.json" "$MET/tune_ours_beta0.6.json"
  cp "$MET/nsweep_N32_s0.csv"  "$MET/tune_ours_beta0.6.csv"
  echo "[reuse] tune_ours_beta0.6 <- nsweep_N32_s0"
fi
for B in 0.2 0.4 0.8 1.0; do
  ev "ours_beta$B" "$OUT/tune/ours_beta$B" "$BENCH/pairs_val.csv" \
     "$BENCH/pairs_main.csv" "tune_ours_beta$B"
done

echo "ALL_EVAL_DONE"
