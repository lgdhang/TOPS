"""Bootstrap uncertainty for the set-level metrics and for their paired differences.

ArtFID and FID are set-level quantities: they are computed from the whole set of results
and therefore have no per-pair value from which a confidence interval could be derived.
This script obtains the interval by resampling the evaluated pairs with replacement and
recomputing the Fréchet distance on every resample.  The same resample is used for every
method, so the difference between two methods on the same resample is a paired
difference and its interval is the interval of the comparison, not of the two methods
separately.

The held-out style pool is kept fixed: it is the reference distribution, not a sample of
results, and resampling it would change the quantity that is being estimated.

Per-pair LPIPS is read from the per-pair CSV written by ``eval_metrics.py`` when it is
available, so that the numbers are identical to the ones in the tables; the art-Inception
features of the results are cached in ``--feat_cache``.

Usage
-----
python eval_bootstrap.py --pairs bench/pairs_main.csv \
    --method ours=out/main/ours --method diffusest=out/main/diffusest \
    --art_ckpt eval/checkpoints/art_inception.pth \
    --pool_npz metrics/pool_cache_v2/style_pool_100.npz \
    --csv_dir metrics --n_boot 1000 --json_out metrics/bootstrap_main.json
"""

import argparse
import csv
import json
import os

import numpy as np
import torch

import eval_metrics as em


def parse_method(spec):
    if "=" not in spec:
        raise SystemExit("--method expects name=out_dir, got %r" % spec)
    name, out_dir = spec.split("=", 1)
    return name.strip(), out_dir.strip()


def load_lpips_csv(csv_dir, name):
    """pair_id -> lpips from the per-pair CSV of a method, or None if unavailable."""
    p = os.path.join(csv_dir, name + ".csv")
    if not os.path.exists(p):
        return None
    out = {}
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("lpips"):
                out[r["pair_id"]] = float(r["lpips"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--method", action="append", required=True,
                    help="name=out_dir, repeatable; the first one is the reference of the "
                         "paired differences")
    ap.add_argument("--art_ckpt", required=True)
    ap.add_argument("--pool_npz", required=True,
                    help="npz with the art features of the held-out style pool")
    ap.add_argument("--csv_dir", default="/root/autodl-tmp/metrics")
    ap.add_argument("--feat_cache", default="/root/autodl-tmp/metrics/feat_cache")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json_out", required=True)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.pairs, encoding="utf-8")))
    methods = [parse_method(m) for m in args.method]

    # ---- which pairs are available for every method (paired analysis) -------------
    avail = None
    paths = {}
    for name, out_dir in methods:
        d = {}
        for r in rows:
            p = em.find_out(out_dir, r["pair_id"])
            if p is not None:
                d[r["pair_id"]] = p
        paths[name] = d
        avail = set(d) if avail is None else (avail & set(d))
    ids = [r["pair_id"] for r in rows if r["pair_id"] in avail]
    n = len(ids)
    if n < 2:
        raise SystemExit("not enough shared pairs: %d" % n)
    print("paired pairs:", n, "of", len(rows))

    bb = em.Backbones(args.art_ckpt)
    os.makedirs(args.feat_cache, exist_ok=True)

    feats, lpips = {}, {}
    for name, _ in methods:
        cache = os.path.join(args.feat_cache, "%s_%d.npz" % (name, n))
        if os.path.exists(cache):
            z = np.load(cache)
            f = z["art"]
        else:
            f = np.concatenate([bb.art_feat(em.load_pil(paths[name][i])) for i in ids], 0)
            np.savez(cache, art=f)
        feats[name] = f

        table = load_lpips_csv(args.csv_dir, name)
        if table is not None and all(i in table for i in ids):
            lpips[name] = np.array([table[i] for i in ids], dtype=np.float64)
        else:                                     # fall back to recomputation
            by_id = {r["pair_id"]: r for r in rows}
            vals = []
            with torch.no_grad():
                for i in ids:
                    gt = em.TFM(em.load_pil(by_id[i]["content"])).unsqueeze(0).to(em.DEVICE)
                    ot = em.TFM(em.load_pil(paths[name][i])).unsqueeze(0).to(em.DEVICE)
                    vals.append(float(bb.lpips(ot, gt).item()))
            lpips[name] = np.array(vals, dtype=np.float64)

    pool = np.load(args.pool_npz)["art"]
    mu_p, s_p = pool.mean(0), np.cov(pool, rowvar=False)

    def artfid_of(name, idx):
        f = feats[name][idx]
        fid = em.frechet(f.mean(0), np.cov(f, rowvar=False), mu_p, s_p)
        return (1.0 + float(lpips[name][idx].mean())) * (1.0 + fid), fid

    full = np.arange(n)
    point = {name: artfid_of(name, full) for name, _ in methods}

    rng = np.random.default_rng(args.seed)
    boot = {name: {"artfid": np.zeros(args.n_boot), "fid": np.zeros(args.n_boot),
                   "lpips": np.zeros(args.n_boot)} for name, _ in methods}
    for b in range(args.n_boot):
        idx = rng.integers(0, n, n)
        for name, _ in methods:
            a, f = artfid_of(name, idx)
            boot[name]["artfid"][b] = a
            boot[name]["fid"][b] = f
            boot[name]["lpips"][b] = float(lpips[name][idx].mean())
        if (b + 1) % 100 == 0:
            print("bootstrap %d/%d" % (b + 1, args.n_boot), flush=True)

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    out = {"n_pairs": n, "n_boot": args.n_boot, "pool_size": int(pool.shape[0]),
           "methods": {}, "differences": {}}
    for name, _ in methods:
        out["methods"][name] = {
            "artfid": float(point[name][0]),
            "artfid_ci": ci(boot[name]["artfid"]),
            "fid": float(point[name][1]),
            "fid_ci": ci(boot[name]["fid"]),
            "lpips": float(lpips[name].mean()),
            "lpips_ci": ci(boot[name]["lpips"]),
        }
    ref = methods[0][0]
    for name, _ in methods[1:]:
        for key in ("artfid", "fid", "lpips"):
            d = boot[ref][key] - boot[name][key]
            point_d = out["methods"][ref][key] - out["methods"][name][key]
            p = 2.0 * min(float((d <= 0).mean()), float((d >= 0).mean()))
            out["differences"]["%s_minus_%s_%s" % (ref, name, key)] = {
                "diff": float(point_d), "ci": ci(d), "p_boot": min(1.0, p),
            }
    os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
