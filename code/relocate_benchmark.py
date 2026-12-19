"""Rewrite the benchmark root inside every CSV of the benchmark directory.

The CSV files of the release store the absolute paths that were used on our machine
(``/root/autodl-tmp/bench/...``).  A user who places the benchmark somewhere else can
run

    python relocate_benchmark.py --bench /path/to/bench --old /root/autodl-tmp/bench

which rewrites the prefix in every ``pairs_*.csv`` file of that directory.  The script
only touches the ``content``, ``style`` and ``style2`` columns and keeps the rest of the
file byte-identical.
"""

import argparse
import csv
import glob
import os

ap = argparse.ArgumentParser()
ap.add_argument("--bench", required=True, help="benchmark directory that holds the CSVs")
ap.add_argument("--old", default="/root/autodl-tmp/bench", help="prefix to replace")
ap.add_argument("--new", default="", help="new prefix; empty means a path relative to "
                                          "the benchmark directory")
a = ap.parse_args()

n_files = n_rows = 0
for p in sorted(glob.glob(os.path.join(a.bench, "pairs_*.csv"))):
    with open(p, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
        fields = fh.seek(0) or next(csv.reader(fh))
    changed = 0
    for r in rows:
        for k in ("content", "style", "style2"):
            v = r.get(k)
            if v and v.startswith(a.old):
                r[k] = a.new + v[len(a.old):].lstrip("/")
                changed += 1
    if changed:
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        n_files += 1
        n_rows += changed
print("rewrote %d paths in %d files" % (n_rows, n_files))
