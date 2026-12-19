"""Layout-sensitivity (LS) experiment.

For every (content, style) pair of the leak subset we stylize twice: once with the
original style reference and once with a patch-permuted copy of the same reference
(identical patch multiset, so palette and local texture are preserved, while the
spatial layout is destroyed).  A method that leaks the reference layout produces
outputs whose *shapes* follow the reference, hence the two outputs differ a lot.

Reported quantities
  ls_lpips        LPIPS(output_orig, output_perm), mean over pairs
  ssc_orig        corr(self-sim(output_orig), self-sim(style_original))
  ssc_perm        corr(self-sim(output_perm), self-sim(style_original))
  ls_ssc          ssc_orig - ssc_perm  (positive = the permuted output still carries
                  the original layout of the reference)
  lpips_content   LPIPS(output, content) for both runs (style/quality sanity check)
"""

import argparse
import csv
import json
import os

import numpy as np
import torch
from PIL import Image

from eval_metrics import (DEVICE, LOSS_LAYERS, PREP_VGG, TFM, Backbones, corr,
                          find_out, load_pil, self_sim)
from eval_stats import paired_bootstrap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs_orig", required=True)
    ap.add_argument("--pairs_perm", nargs="+", required=True)
    ap.add_argument("--out_orig", required=True)
    ap.add_argument("--out_perm", nargs="+", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--art_ckpt", required=True)
    ap.add_argument("--csv_out", default="metrics/leak_per_pair.csv")
    ap.add_argument("--json_out", default="metrics/leak_summary.json")
    args = ap.parse_args()

    assert len(args.pairs_perm) == len(args.out_perm)
    rows = list(csv.DictReader(open(args.pairs_orig, encoding="utf-8")))
    bb = Backbones(args.art_ckpt)
    os.makedirs(os.path.dirname(args.csv_out) or ".", exist_ok=True)

    fields = ["method", "pair_id", "perm", "ls_lpips", "ssc_orig", "ssc_perm", "ls_ssc",
              "lpips_content_orig", "lpips_content_perm"]
    fout = open(args.csv_out, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(fout, fieldnames=fields)
    w.writeheader()

    per_perm = {i: {"ls": [], "ls_ssc": [], "c_orig": [], "c_perm": []} for i in range(len(args.out_perm))}

    for r in rows:
        op = find_out(args.out_orig, r["pair_id"])
        if op is None:
            continue
        g = load_pil(op)
        c = load_pil(r["content"])
        s = load_pil(r["style"])
        gt = TFM(c).unsqueeze(0).to(DEVICE)
        ot = TFM(g).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            cf = bb.vgg(PREP_VGG(c).unsqueeze(0).to(DEVICE), LOSS_LAYERS)
            sf = bb.vgg(PREP_VGG(s).unsqueeze(0).to(DEVICE), LOSS_LAYERS)
            gf = bb.vgg(PREP_VGG(g).unsqueeze(0).to(DEVICE), LOSS_LAYERS)
            ss_c, ss_s, ss_o = self_sim(cf[2]), self_sim(sf[2]), self_sim(gf[2])
            ssc_orig = corr(ss_o, ss_s)
            lp_c_orig = float(bb.lpips(ot, gt).item())

        for i, (pcsv, pdir) in enumerate(zip(args.pairs_perm, args.out_perm)):
            prow = next((x for x in csv.DictReader(open(pcsv, encoding="utf-8"))
                         if x["pair_id"] == r["pair_id"]), None)
            pp = find_out(pdir, r["pair_id"])
            if prow is None or pp is None:
                continue
            gp = load_pil(pp)
            pt = TFM(gp).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                ls = float(bb.lpips(ot, pt).item())
                gpf = bb.vgg(PREP_VGG(gp).unsqueeze(0).to(DEVICE), LOSS_LAYERS)
                ssc_perm = corr(self_sim(gpf[2]), ss_s)
                lp_c_perm = float(bb.lpips(pt, gt).item())
            w.writerow({"method": args.method, "pair_id": r["pair_id"], "perm": i,
                        "ls_lpips": ls, "ssc_orig": ssc_orig, "ssc_perm": ssc_perm,
                        "ls_ssc": ssc_orig - ssc_perm,
                        "lpips_content_orig": lp_c_orig, "lpips_content_perm": lp_c_perm})
            fout.flush()
            d = per_perm[i]
            d["ls"].append(ls)
            d["ls_ssc"].append(ssc_orig - ssc_perm)
            d["c_orig"].append(lp_c_orig)
            d["c_perm"].append(lp_c_perm)
    fout.close()

    summ = {"method": args.method, "n_pairs": len(rows), "per_permutation": {}}
    all_ls, all_ssc = [], []
    for i, d in per_perm.items():
        if not d["ls"]:
            continue
        all_ls += d["ls"]
        all_ssc += d["ls_ssc"]
        summ["per_permutation"][str(i)] = {
            "ls_lpips_mean": float(np.mean(d["ls"])),
            "ls_ssc_mean": float(np.mean(d["ls_ssc"])),
            "lpips_content_orig": float(np.mean(d["c_orig"])),
            "lpips_content_perm": float(np.mean(d["c_perm"])),
            "n": len(d["ls"]),
        }
    if all_ls:
        summ["ls_lpips_mean"] = float(np.mean(all_ls))
        summ["ls_ssc_mean"] = float(np.mean(all_ssc))
        m, lo, hi = paired_bootstrap(all_ls, [0.0] * len(all_ls))
        summ["ls_lpips_ci95"] = [lo, hi]
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=2, ensure_ascii=False)
    print(json.dumps(summ, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
