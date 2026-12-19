#!/usr/bin/env python
"""Run one experiment stage and record its wall-clock time in the ledger.

Budget accounting
-----------------
Several stages run concurrently on the single GPU of this machine, so the sum of the
per-stage wall clocks over-counts the GPU time (a stage that shares the GPU with three
others takes about four times as long as it would alone).  The quantity that the 30 h
budget refers to is the time during which the GPU is busy, i.e. the length of the union
of the [start, end] intervals of all stages.  Both numbers are printed and the union is
the one used for the budget guard; the raw per-stage sum is kept in the ledger for
reference.

A stage that is currently running is not in the ledger yet (a row is appended when it
ends), so every stage writes a marker file while it runs and the guard adds the elapsed
time of every marker to the union.

    python run_stage.py --name main_ours --log logs/main_ours.log -- \
        python run_batch.py --pairs ... --out_dir ...

The ledger is written to $LEDGER (default /root/autodl-tmp/exp/ledger.csv).
"""

import argparse
import csv
import datetime as dt
import glob
import os
import subprocess
import sys
import time

LEDGER = os.environ.get("LEDGER", "/root/autodl-tmp/exp/ledger.csv")
RUNNING = os.path.join(os.path.dirname(LEDGER), "running")
FIELDS = ["stage", "start_iso", "end_iso", "seconds", "gpu_hours", "exit_code", "note"]


def append(row):
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    new = not os.path.exists(LEDGER)
    with open(LEDGER, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def intervals():
    """All [start, end] intervals of finished stages plus the open intervals of the
    stages that are running right now."""
    iv = []
    if os.path.exists(LEDGER):
        with open(LEDGER, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    s = dt.datetime.fromisoformat(r["start_iso"])
                    e = dt.datetime.fromisoformat(r["end_iso"])
                except (KeyError, ValueError):
                    continue
                iv.append((s, e))
    now = dt.datetime.now()
    for p in glob.glob(os.path.join(RUNNING, "*.start")):
        try:
            with open(p, encoding="utf-8") as f:
                iv.append((dt.datetime.fromisoformat(f.read().strip()), now))
        except (OSError, ValueError):
            continue
    return iv


def usage():
    """(sum of per-stage wall clocks, union of the intervals) in hours."""
    iv = sorted(intervals())
    raw = sum((e - s).total_seconds() for s, e in iv)
    merged = []
    for s, e in iv:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    busy = sum((e - s).total_seconds() for s, e in merged)
    return raw / 3600.0, busy / 3600.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--log", default="")
    ap.add_argument("--budget_hours", type=float, default=30.0)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()

    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        raise SystemExit("no command given")

    raw, busy = usage()
    print(f"[ledger] GPU-busy time so far {busy:.2f} h of {a.budget_hours:.1f} h "
          f"(sum of per-stage wall clocks {raw:.2f} h, stages share one GPU)",
          flush=True)
    if busy >= a.budget_hours:
        raise SystemExit(f"[ledger] budget exhausted ({busy:.2f} h); refusing to start {a.name}")

    t0 = time.time()
    start_iso = dt.datetime.now().isoformat(timespec="seconds")
    os.makedirs(RUNNING, exist_ok=True)
    marker = os.path.join(RUNNING, f"{a.name}.start")
    with open(marker, "w", encoding="utf-8") as f:
        f.write(start_iso)
    try:
        if a.log:
            os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
            with open(a.log, "w", encoding="utf-8") as lf:
                rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT)
        else:
            rc = subprocess.call(cmd)
    finally:
        try:
            os.remove(marker)
        except OSError:
            pass
    sec = time.time() - t0
    hours = sec / 3600.0
    append({"stage": a.name, "start_iso": start_iso,
            "end_iso": dt.datetime.now().isoformat(timespec="seconds"),
            "seconds": f"{sec:.1f}", "gpu_hours": f"{hours:.4f}",
            "exit_code": rc, "note": a.note})
    raw2, busy2 = usage()
    print(f"[ledger] {a.name}: {sec:.1f}s = {hours:.3f} h, exit={rc}; "
          f"GPU-busy total {busy2:.2f} h (raw sum {raw2:.2f} h)", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
