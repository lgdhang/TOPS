"""Collect every measurement into one results.json and print the LaTeX table bodies.

Reads
-----
/root/autodl-tmp/metrics/*.json, *.csv   per-directory summaries and per-image metrics
/root/autodl-tmp/out/**/_runs.jsonl      per-image run records (runtime, peak memory)

Writes
------
/root/autodl-tmp/metrics/results.json    every aggregated number
/root/autodl-tmp/metrics/tables.tex      LaTeX row fragments for the manuscript tables
"""

import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats

MET = "/root/autodl-tmp/metrics"
OUT = "/root/autodl-tmp/out"

MAIN = ["gatys", "diffusest", "styleid", "zstar", "ours", "ours_noquant"]
ABL = ["full", "noquant", "no_rgsa", "no_conv", "noquant_no_rgsa",
       "budget_random", "budget_pool", "N4", "N8", "N16", "N64",
       "beta0.2", "beta0.4", "beta0.8", "beta1.0",
       "layers_low", "layers_mid", "layers_high"]
NS = [4, 8, 16, 32, 64]
PER_IMAGE = ["lpips", "content_loss", "style_loss", "clip_content", "clip_style",
             "ssim_edge", "ssm_c", "ssc", "dino_copy"]


def load_json(tag):
    p = os.path.join(MET, tag + ".json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_csv(tag):
    p = os.path.join(MET, tag + ".csv")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def runs(dirpath):
    p = os.path.join(dirpath, "_runs.jsonl")
    if not os.path.exists(p):
        return []
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def mean_time(dirpath):
    """Return (generation s/pair, reference inversion s/image, peak memory GB).

    ``time_s`` (StyleID, Z*) already covers everything the driver executes for a pair,
    including the inversions it performs itself.  The BLIP drivers report the inversion
    of the two references separately, because that step is shared, cached and identical
    for every BLIP-Diffusion method; it is therefore reported in its own column.
    """
    rs = runs(dirpath)
    if not rs:
        return None, None, None
    t, inv, m = [], [], []
    for r in rs:
        if r.get("time_s") is not None:
            t.append(float(r["time_s"]))
        else:
            t.append(float((r.get("denoise_time_s") or 0) + (r.get("decode_time_s") or 0)))
        ci = r.get("content_inversion_time_s") or 0.0
        si = r.get("style_inversion_time_s") or 0.0
        if ci or si:
            inv.append(float(ci + si))
        if r.get("peak_mem_gb") is not None:
            m.append(float(r["peak_mem_gb"]))
    return (float(np.mean(t)) if t else None,
            float(np.mean(inv)) if inv else None,
            float(np.max(m)) if m else None)


def col(rows, key):
    return np.array([float(r[key]) for r in rows if r.get(key) not in (None, "")],
                    dtype=float)


def zstar_inversion():
    """Mean content null-text inversion and style DDIM inversion time of Z*, parsed from
    the driver logs (the drivers print them only when the cache entry is created)."""
    import re
    c, s = [], []
    for p in glob.glob("/root/autodl-tmp/logs/*zstar*.log") + \
            glob.glob("/root/autodl-tmp/logs/measure*.log"):
        try:
            txt = open(p, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        c += [float(x) for x in re.findall(r"\[invert-content\][^\n]*?([0-9.]+)s", txt)]
        s += [float(x) for x in re.findall(r"\[invert-style\][^\n]*?([0-9.]+)s", txt)]
    if not c and not s:
        return None
    return {"content": float(np.mean(c)) if c else None,
            "style": float(np.mean(s)) if s else None,
            "n_content": len(c), "n_style": len(s)}


def blip_inversion():
    """Fresh inversion cost of the two references, measured on an idle GPU with an empty
    cache (see measure_inversion.sh)."""
    rs = runs(os.path.join(OUT, "measure", "blip"))
    v = [float((r.get("content_inversion_time_s") or 0)
               + (r.get("style_inversion_time_s") or 0)) for r in rs]
    v = [x for x in v if x > 0]
    return float(np.mean(v)) if v else None


def summarise(tag):
    rows = load_csv(tag)
    js = load_json(tag)
    if not rows:
        return None
    out = {"n": len(rows)}
    for k in PER_IMAGE:
        v = col(rows, k)
        out[k] = float(v.mean()) if len(v) else None
    if js:
        for k in ("artfid_style_pool", "fid_art_style_pool", "fid_inception_style_pool",
                  "n_ref_style_pool"):
            out[k] = js.get(k)
    return out


def bootstrap_ci(d, n_boot=10000, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_stats(tag_a, tag_b, key):
    ra = {r["pair_id"]: r for r in load_csv(tag_a)}
    rb = {r["pair_id"]: r for r in load_csv(tag_b)}
    ids = sorted(set(ra) & set(rb))
    if len(ids) < 5:
        return None
    a = np.array([float(ra[i][key]) for i in ids])
    b = np.array([float(rb[i][key]) for i in ids])
    d = a - b
    lo, hi = bootstrap_ci(d)
    try:
        p = float(stats.wilcoxon(d).pvalue)
    except Exception:
        p = float("nan")
    return {"n": len(ids), "delta": float(d.mean()), "lo": lo, "hi": hi, "p": p}


def friedman(tags, key):
    cols = []
    for t in tags:
        rows = {r["pair_id"]: float(r[key]) for r in load_csv(t)}
        cols.append(rows)
    ids = set.intersection(*[set(c) for c in cols]) if cols else set()
    if len(ids) < 5 or len(cols) < 3:
        return None
    ids = sorted(ids)
    mat = np.array([[c[i] for i in ids] for c in cols]).T
    try:
        st, p = stats.friedmanchisquare(*[mat[:, j] for j in range(mat.shape[1])])
    except Exception:
        return None
    return {"chi2": float(st), "p": float(p), "n": len(ids), "k": mat.shape[1]}


def fmt(v, nd=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    return f"{v:.{nd}f}"


def main():
    res = {}
    tex = []

    # ---------------------------------------------------------------- main table
    res["main"] = {}
    for m in MAIN:
        s = summarise(f"main_{m}")
        if s is None:
            continue
        tdir = "noquant" if m == "ours_noquant" else m
        t, inv, mem = mean_time(os.path.join(OUT, "time", tdir))
        if t is None:
            t, inv, mem = mean_time(os.path.join(OUT, "main", m))
        s["time_s"] = t
        s["inversion_s"] = inv
        s["peak_mem_gb"] = mem
        res["main"][m] = s

    # ---------------------------------------------------------------- stats table
    res["stats"] = {}
    for b in ["gatys", "diffusest", "styleid", "zstar"]:
        res["stats"][b] = {k: paired_stats("main_ours", f"main_{b}", k)
                           for k in ("lpips", "ssm_c", "ssc")}
    res["friedman"] = {k: friedman([f"main_{m}" for m in MAIN], k)
                       for k in ("lpips", "ssm_c", "ssc")}

    # ---------------------------------------------------------------- leakage
    # The manuscript reports the layout sensitivity on the first 50 pairs of the leakage
    # subset for every method (uniform budget across methods); the 100-pair values of the
    # BLIP-Diffusion methods are kept separately for the supplementary material.
    res["leak"] = {}
    res["leak100"] = {}
    for m in ["gatys", "diffusest", "styleid", "zstar", "ours", "ours_noquant"]:
        stem = "noquant" if m == "ours_noquant" else m
        js = load_json(f"leak50_{stem}")
        rows = load_csv(f"leak50_{stem}")
        if js is None:
            continue
        d = {"ls": js.get("ls_lpips_mean"),
             "ls_ssc": js.get("ls_ssc_mean"),
             "ls_ci": js.get("ls_lpips_ci95"),
             "n": js.get("n_pairs")}
        if rows:
            d["ssc_orig"] = float(col(rows, "ssc_orig").mean())
            d["ssc_perm"] = float(col(rows, "ssc_perm").mean())
            d["lpips_c_orig"] = float(col(rows, "lpips_content_orig").mean())
            d["lpips_c_perm"] = float(col(rows, "lpips_content_perm").mean())
        res["leak"][m] = d
        js100 = load_json(f"leak_{stem}")
        if js100 is not None:
            res["leak100"][m] = {"ls": js100.get("ls_lpips_mean"),
                                 "ls_ssc": js100.get("ls_ssc_mean"),
                                 "n": js100.get("n_pairs")}
    js = load_json("leak50_noise_floor") or load_json("leak_noise_floor")
    if js:
        res["leak_noise_floor"] = {"ls": js.get("ls_lpips_mean"),
                                   "n": js.get("n_pairs")}

    # ---------------------------------------------------------------- normalized leakage
    # LS divided by the style floor, i.e. by the mean LPIPS between the results obtained
    # for the same content image with two different references.  This is the quantity that
    # is comparable across methods of different stylization strength.
    res["leaknorm"] = {}
    for stem in ["gatys", "diffusest", "styleid", "zstar", "ours", "noquant",
                 "budget_random", "budget_pool", "no_rgsa", "noquant_no_rgsa",
                 "layers_low", "layers_mid", "layers_high"]:
        js = load_json(f"leaknorm_{stem}")
        if not js:
            continue
        res["leaknorm"][stem] = {"ls": js.get("ls_lpips_mean"),
                                 "ls_ci": js.get("ls_lpips_ci95"),
                                 "sf": js.get("style_floor_mean"),
                                 "sf_ci": js.get("style_floor_ci95"),
                                 "ratio": js.get("ratio_mean"),
                                 "ratio_ci": js.get("ratio_ci95"),
                                 "n_floor_pairs": js.get("n_floor_pairs")}
    jp = load_json("leak50_paired")
    if jp:
        res["leak_paired"] = jp

    # ---------------------------------------------------------------- trade-off
    res["trade"] = {}
    for p in sorted(glob.glob(os.path.join(MET, "trade_*.json"))):
        tag = os.path.basename(p)[:-5]
        s = summarise(tag)
        if s:
            res["trade"][tag] = s

    # ---------------------------------------------------------------- ablation
    res["abl"] = {}
    for v in ABL:
        s = summarise(f"abl_{v}")
        if s is None:
            continue
        t, inv, mem = mean_time(os.path.join(OUT, "abl", v))
        s["time_s"] = t
        # layout sensitivity of the variant: the 50-pair measurement is the one reported
        # in the manuscript; the 100-pair file is kept as a fallback.
        lj = (load_json(f"leak50_{v}") or load_json(f"leak50_layers_{v}")
              or load_json(f"leak_abl_{v}"))
        if lj is None and v == "full":
            lj = load_json("leak50_ours")
        if lj is None and v == "noquant":
            lj = load_json("leak50_noquant")
        s["ls"] = lj.get("ls_lpips_mean") if lj else None
        s["ls_ci"] = lj.get("ls_lpips_ci95") if lj else None
        res["abl"][v] = s

    # ---------------------------------------------------------------- n sweep
    res["nsweep"] = {}
    for N in NS:
        vals = [summarise(f"nsweep_N{N}_s{s}") for s in (0, 1, 2)]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        d = {"n_seeds": len(vals)}
        for k in ("artfid_style_pool", "fid_art_style_pool", "ssm_c", "lpips"):
            arr = np.array([v[k] for v in vals if v.get(k) is not None], dtype=float)
            d[k] = float(arr.mean()) if len(arr) else None
            d[k + "_std"] = float(arr.std(ddof=0)) if len(arr) else None
        t = [mean_time(os.path.join(OUT, "nsweep", f"N{N}_s{s}"))[0] for s in (0, 1, 2)]
        t = [x for x in t if x is not None]
        d["time_s"] = float(np.mean(t)) if t else None
        lj = load_json(f"leak_nsweep_N{N}")
        d["ls"] = lj.get("ls_lpips_mean") if lj else None
        res["nsweep"][str(N)] = d

    # ---------------------------------------------------------------- tuning
    res["tune"] = {}
    for tag in sorted(os.path.basename(p)[:-5] for p in glob.glob(MET + "/tune*.json")):
        s = summarise(tag)
        if s:
            res["tune"][tag] = s
    for tag in sorted(os.path.basename(p)[:-5] for p in glob.glob(MET + "/tune2*.json")):
        s = summarise(tag)
        if s:
            res["tune"][tag] = s

    # ---------------------------------------------------------------- runtime
    res["time"] = {}
    for m in MAIN:
        tdir = "noquant" if m == "ours_noquant" else m
        t, inv, mem = mean_time(os.path.join(OUT, "time", tdir))
        res["time"][m] = {"time_s": t, "inversion_s": inv, "peak_mem_gb": mem}
    # stage split of our method
    rs = runs(os.path.join(OUT, "time", "ours"))
    if rs:
        res["time"]["ours_stages"] = {
            "inversion": float(np.mean([(r.get("content_inversion_time_s") or 0)
                                        + (r.get("style_inversion_time_s") or 0)
                                        for r in rs])),
            "denoise": float(np.mean([r.get("denoise_time_s") or 0 for r in rs])),
            "decode": float(np.mean([r.get("decode_time_s") or 0 for r in rs])),
        }
    zi = zstar_inversion()
    if zi:
        res["time"]["zstar_inversion"] = zi
        if zi["content"] is not None and zi["style"] is not None:
            res["time"]["zstar"]["inversion_s"] = zi["content"] + zi["style"]
    bi = blip_inversion()
    if bi is not None:
        for k in ("ours", "ours_noquant", "diffusest"):
            if k in res["time"]:
                res["time"][k]["inversion_s"] = bi
        res["time"]["blip_inversion_s"] = bi

    with open(os.path.join(MET, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    # ---------------------------------------------------------------- LaTeX
    order = [("gatys", "Gatys \\cite{gatys2016image}"),
             ("diffusest", "DiffuseST \\cite{hu2024diffusest}"),
             ("styleid", "StyleID \\cite{chung2024style}"),
             ("zstar", "Z* \\cite{deng2024z}"),
             ("ours", "Ours"),
             ("ours_noquant", "Ours (w/o quantization)")]
    tex.append("% ---- table:quantitative ----")
    for k, name in order:
        s = res["main"].get(k)
        if s is None:
            continue
        tex.append(f"{name} & {fmt(s.get('artfid_style_pool'), 2)} & "
                   f"{fmt(s.get('fid_art_style_pool'), 2)} & {fmt(s.get('lpips'))} & "
                   f"{fmt(s.get('content_loss'), 4)} & {fmt(s.get('style_loss'), 1)} & "
                   f"{fmt(s.get('clip_style'))} & {fmt(s.get('time_s'), 2)} \\\\")
    tex.append("% ---- table:structure ----")
    for k, name in order:
        s = res["main"].get(k)
        lk = res["leak"].get(k, {})
        if s is None:
            continue
        tex.append(f"{name} & {fmt(s.get('ssim_edge'))} & {fmt(s.get('ssm_c'))} & "
                   f"{fmt(s.get('ssc'))} & {fmt(s.get('dino_copy'))} & "
                   f"{fmt(lk.get('ls'))} \\\\")
    if "leak_noise_floor" in res:
        tex.append(f"Noise floor & -- & -- & -- & -- & "
                   f"{fmt(res['leak_noise_floor']['ls'])} \\\\")
    tex.append("% ---- table:stats ----")
    for b in ["gatys", "diffusest", "styleid", "zstar"]:
        d = res["stats"].get(b)
        if not d:
            continue
        cells = []
        for key in ("lpips", "ssm_c", "ssc"):
            x = d.get(key)
            if x is None:
                cells.append("-- & --")
            else:
                cells.append(f"{x['delta']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] & "
                             f"{x['p']:.2e}")
        tex.append(f"{b} & " + " & ".join(cells) + " \\\\")
    for key in ("lpips", "ssm_c", "ssc"):
        fr = res["friedman"].get(key)
        if fr:
            tex.append(f"% friedman {key}: chi2={fr['chi2']:.2f} p={fr['p']:.2e} "
                       f"n={fr['n']} k={fr['k']}")
    tex.append("% ---- table:leak ----")
    for k, name in order:
        lk = res["leak"].get(k)
        if not lk:
            continue
        tex.append(f"{name} & {fmt(lk.get('ssc_orig'))} & {fmt(lk.get('ssc_perm'))} & "
                   f"{fmt(lk.get('ls_ssc'))} & {fmt(lk.get('lpips_c_orig'))} & "
                   f"{fmt(lk.get('lpips_c_perm'))} \\\\")
    tex.append("% ---- table:budget ----")
    for v, tok, agg, rgsa in [("noquant", "$HW$ (hard injection)", "none", "yes"),
                              ("budget_random", "$32$", "random sample", "yes"),
                              ("budget_pool", "$32$", "average pooling", "yes"),
                              ("full", "$32$", "clustering (ours)", "yes"),
                              ("noquant_no_rgsa", "$HW$ (hard injection)", "none", "no"),
                              ("no_rgsa", "$32$", "clustering (ours)", "no")]:
        s = res["abl"].get(v)
        if s is None:
            continue
        tex.append(f"{tok} & {agg} & {rgsa} & {fmt(s.get('artfid_style_pool'), 2)} & "
                   f"{fmt(s.get('lpips'))} & {fmt(s.get('style_loss'), 1)} & "
                   f"{fmt(s.get('ssm_c'))} & {fmt(s.get('ls'))} \\\\")
    tex.append("% ---- table:nsweep ----")
    for N in NS:
        d = res["nsweep"].get(str(N))
        if not d:
            continue
        tex.append(f"{N} & {fmt(d.get('artfid_style_pool'), 2)} "
                   f"({fmt(d.get('artfid_style_pool_std'), 2)}) & "
                   f"{fmt(d.get('ssm_c'))} ({fmt(d.get('ssm_c_std'))}) & "
                   f"{fmt(d.get('ls'))} & {fmt(d.get('time_s'), 2)} \\\\")
    tex.append("% ---- table:ablation ----")
    for v in ABL:
        s = res["abl"].get(v)
        if s is None:
            continue
        tex.append(f"{v} & {fmt(s.get('artfid_style_pool'), 2)} & {fmt(s.get('lpips'))} & "
                   f"{fmt(s.get('style_loss'), 1)} & {fmt(s.get('ls'))} & "
                   f"{fmt(s.get('time_s'), 2)} \\\\")
    tex.append("% ---- table:runtime ----")
    for k, name in order:
        d = res["time"].get(k)
        if not d or d.get("time_s") is None:
            continue
        tex.append(f"{name} & {fmt(d.get('inversion_s'), 1)} & {fmt(d['time_s'], 2)} & "
                   f"{fmt(d.get('peak_mem_gb'), 2)} \\\\")
    if "ours_stages" in res["time"]:
        st = res["time"]["ours_stages"]
        tex.append(f"% ours stages: inversion {st['inversion']:.2f}s, "
                   f"denoise {st['denoise']:.2f}s, decode {st['decode']:.2f}s")
    if "zstar_inversion" in res["time"]:
        zi = res["time"]["zstar_inversion"]
        tex.append(f"% zstar inversion: content {zi['content']}s (n={zi['n_content']}), "
                   f"style {zi['style']}s (n={zi['n_style']})")
    tex.append("% ---- tuning ----")
    for tag, s in sorted(res["tune"].items()):
        tex.append(f"% {tag}: ArtFID {fmt(s.get('artfid_style_pool'), 2)} "
                   f"FID {fmt(s.get('fid_art_style_pool'), 2)} LPIPS {fmt(s.get('lpips'))} "
                   f"SSM-C {fmt(s.get('ssm_c'))} SSC {fmt(s.get('ssc'))}")

    with open(os.path.join(MET, "tables.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")
    print("\n".join(tex))
    print("\n[ok] wrote results.json and tables.tex")


if __name__ == "__main__":
    main()
