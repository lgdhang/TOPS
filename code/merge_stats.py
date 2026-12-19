# -*- coding: utf-8 -*-
"""Merge the paired statistics of the recommended configuration into results.json.

Table 4 of the manuscript reports the paired comparison of the recommended
configuration (hard injection, main_ours_noquant) with each baseline, so the
"stats" and "friedman" keys of results.json must hold the values recomputed
with that reference.  Usage: merge_stats.py results.json stats_noquant.json
"""
import json
import shutil
import sys

res_path, stats_path = sys.argv[1], sys.argv[2]
shutil.copyfile(res_path, res_path.replace(".json", "_before_stats_merge.json"))

with open(res_path, encoding="utf-8") as f:
    res = json.load(f)
with open(stats_path, encoding="utf-8") as f:
    new = json.load(f)

old_keys = sorted(res.get("stats", {}).keys())
res["stats"] = new["stats"]
res["friedman"] = new["friedman"]
with open(res_path, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1)

print("stats keys before:", old_keys)
print("stats keys after :", sorted(res["stats"].keys()))
print("friedman lpips chi2:", res["friedman"]["lpips"]["chi2"])
for b in sorted(res["stats"]):
    x = res["stats"][b].get("lpips", {})
    print("  %-10s lpips delta %+.4f [%+.4f, %+.4f] p=%s" % (b, x.get("delta", 0), x.get("lo", 0), x.get("hi", 0), x.get("p")))
