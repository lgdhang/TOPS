#!/bin/bash
date
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo "--- python procs"
ps aux | grep '[p]ython' | wc -l
echo "--- out counts"
for d in /root/autodl-tmp/out/main/* /root/autodl-tmp/out/leak/* /root/autodl-tmp/out/abl/*; do
  if [ -d "$d" ]; then echo "$(basename $(dirname $d))/$(basename $d) $(ls $d | wc -l)"; fi
done
echo "--- tail all_blip"
tail -3 /root/autodl-tmp/logs/all_blip.log
echo "--- tail rest"
tail -3 /root/autodl-tmp/logs/rest.log
echo "--- tail eval_tune2"
tail -3 /root/autodl-tmp/logs/eval_tune2.log
echo "--- ledger"
tail -8 /root/autodl-tmp/exp/ledger.csv
echo "--- metrics"
ls /root/autodl-tmp/metrics/ | tail -20
