#!/bin/bash
# Layout-sensitivity evaluation (Definition 4.1) for every method and every same-budget
# variant.
#
# LS = LPIPS between the output obtained with the original reference and the output
# obtained with a patch-permuted reference; two independent permutations are used.
#
# The value reported in the manuscript is measured on the first 50 pairs of the leakage
# subset for every method, so that the comparison is uniform; the 100-pair values of the
# BLIP-Diffusion methods are computed as well and reported in the supplementary material.
set -u
cd /root/autodl-tmp/TOPS_code_v2
PY=/root/miniconda3/bin/python
BENCH=/root/autodl-tmp/bench
OUT=/root/autodl-tmp/out
MET=/root/autodl-tmp/metrics
CKPT=/root/autodl-tmp/eval/checkpoints/art_inception.pth
export PYTHONPATH=/root/autodl-tmp/eval
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p "$MET"

lk () {  # tag, method, out_orig, out_perm1, out_perm2, pairs_orig, pairs_perm1, pairs_perm2
  local tag="$1" method="$2" oo="$3" p1="$4" p2="$5" po="$6" q1="$7" q2="$8"
  if [ -f "$MET/${tag}.json" ]; then echo "[skip] $tag"; return; fi
  if [ ! -d "$oo" ] || [ ! -d "$p1" ] || [ ! -d "$p2" ]; then echo "[miss] $tag"; return; fi
  echo "[leak] $tag"
  $PY eval_leak.py --pairs_orig "$po" --pairs_perm "$q1" "$q2" \
    --out_orig "$oo" --out_perm "$p1" "$p2" --method "$method" --art_ckpt "$CKPT" \
    --csv_out "$MET/${tag}.csv" --json_out "$MET/${tag}.json" > "$MET/${tag}.log" 2>&1
  echo "[done] $tag exit=$?"
}

echo "########## 50-pair subset, every method (reported in the manuscript) ##########"
for m in ours noquant diffusest styleid zstar gatys; do
  lk "leak50_$m" "$m" "$OUT/main/${m/noquant/ours_noquant}" "$OUT/leak/${m}_perm1" "$OUT/leak/${m}_perm2" \
     "$BENCH/pairs_leak50_orig.csv" "$BENCH/pairs_leak50_perm1.csv" \
     "$BENCH/pairs_leak50_perm2.csv"
done

echo "########## 100-pair subset, BLIP-Diffusion methods (supplementary) ##########"
for m in ours noquant diffusest; do
  lk "leak_$m" "$m" "$OUT/main/${m/noquant/ours_noquant}" "$OUT/leak/${m}_perm1" "$OUT/leak/${m}_perm2" \
     "$BENCH/pairs_leak_orig.csv" "$BENCH/pairs_leak_perm1.csv" \
     "$BENCH/pairs_leak_perm2.csv"
done

echo "########## noise floor (identical reference, two seeds) ##########"
lk "leak50_noise_floor" "noise_floor" "$OUT/leak/noise_seed0" "$OUT/leak/noise_seed1" \
   "$OUT/leak/noise_seed1" "$BENCH/pairs_leak50_orig.csv" \
   "$BENCH/pairs_leak50_orig.csv" "$BENCH/pairs_leak50_orig.csv"
lk "leak_noise_floor" "noise_floor" "$OUT/leak/noise_seed0" "$OUT/leak/noise_seed1" \
   "$OUT/leak/noise_seed1" "$BENCH/pairs_leak_orig.csv" \
   "$BENCH/pairs_leak_orig.csv" "$BENCH/pairs_leak_orig.csv"

echo "########## same-budget variants, 50 pairs ##########"
for v in full noquant noquant_no_rgsa budget_random budget_pool no_rgsa; do
  lk "leak_abl_$v" "abl_$v" "$OUT/abl/$v" "$OUT/abl/leak_${v}_perm1" \
     "$OUT/abl/leak_${v}_perm2" "$BENCH/pairs_leak50_orig.csv" \
     "$BENCH/pairs_leak50_perm1.csv" "$BENCH/pairs_leak50_perm2.csv"
done

echo "########## prototype-count sweep, 50 pairs ##########"
for N in 4 8 16 32 64; do
  lk "leak_nsweep_N$N" "nsweep_N$N" "$OUT/nsweep/leak_N${N}_orig" \
     "$OUT/nsweep/leak_N${N}_perm1" "$OUT/nsweep/leak_N${N}_perm2" \
     "$BENCH/pairs_leak50_orig.csv" "$BENCH/pairs_leak50_perm1.csv" \
     "$BENCH/pairs_leak50_perm2.csv"
done

echo "ALL_LEAK_EVAL_DONE"
