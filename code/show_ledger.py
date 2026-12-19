#!/usr/bin/env python
"""Print the GPU-hour ledger of the revision experiments."""

import csv
import os
import sys

LEDGER = os.environ.get("LEDGER", "/root/autodl-tmp/exp/ledger.csv")
BUDGET = float(os.environ.get("BUDGET_HOURS", "30"))


def main():
    if not os.path.exists(LEDGER):
        print("no ledger yet")
        return
    with open(LEDGER, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    total = 0.0
    print(f"{'stage':38s} {'hours':>8s} {'cum':>8s}  exit  note")
    for r in rows:
        h = float(r["gpu_hours"])
        total += h
        print(f"{r['stage']:38s} {h:8.3f} {total:8.3f}  {r['exit_code']:>4s}  {r['note']}")
    print(f"\nTOTAL {total:.3f} h of {BUDGET:.1f} h budget "
          f"({100 * total / BUDGET:.1f}%), remaining {BUDGET - total:.3f} h")


if __name__ == "__main__":
    sys.exit(main())
