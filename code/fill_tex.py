# -*- coding: utf-8 -*-
"""Fill every \\todoval{...} placeholder of TOPS_revised.tex with the measured values.

Usage:  python fill_tex.py results.json TOPS_revised.tex [--out OUT.tex] [--study study.json]

The script never invents a number: if a value is missing from results.json the
placeholder is left untouched and reported, so that a missing measurement stays
visible instead of being silently replaced by a guess.
"""

import json
import re
import sys

RES = json.load(open(sys.argv[1], encoding="utf-8"))
TEX = sys.argv[2]
OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else TEX
STUDY = json.load(open(sys.argv[sys.argv.index("--study") + 1], encoding="utf-8")) \
    if "--study" in sys.argv else None

MISS = []


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def f(v, nd=3, scale=1.0):
    v = num(v)
    if v is None:
        return "--"
    return f"{v * scale:.{nd}f}"


def ptex(p):
    p = num(p)
    if p is None:
        return "--"
    if p < 1e-4:
        return "$<10^{-4}$"
    return f"{p:.4f}"


def mark(cells, values, directions):
    """Deprecated helper kept out of the pipeline."""
    raise NotImplementedError


# --------------------------------------------------------------------- builders
MAIN_ORDER = [("gatys", "Gatys"),
              ("diffusest", "DiffuseST"),
              ("styleid", "StyleID"),
              ("zstar", "Z*"),
              ("ours", "Ours (prototype path)"),
              ("ours_noquant", "Ours")]
MAIN_DIRS = ["down", "down", "down", "down", "down", "up", "down"]


def build_quantitative():
    rows = {}
    vals = {}
    for k, name in MAIN_ORDER:
        s = RES["main"].get(k)
        if not s:
            continue
        vals[name] = [s.get("artfid_style_pool"), s.get("fid_art_style_pool"),
                      s.get("lpips"), s.get("content_loss"), s.get("style_loss"),
                      s.get("clip_style"), s.get("time_s")]
    names = list(vals)
    cells = {}
    for name in names:
        v = vals[name]
        cells[name] = [f(v[0], 2), f(v[1], 2), f(v[2], 3),
                       f(v[3], 1, 1e-3), f(v[4], 2, 1e-6),
                       f(v[5], 3), f(v[6], 2)]
    if names:
        cols = [[vals[n][j] for n in names] for j in range(7)]
        for j in range(7):
            ranked = sorted([(num(x), n) for x, n in zip(cols[j], names)
                             if num(x) is not None],
                            key=lambda t: t[0] if MAIN_DIRS[j] == "down" else -t[0])
            for rank, (_, n) in enumerate(ranked[:2]):
                cells[n][j] = ("\\textbf{%s}" if rank == 0 else "\\underline{%s}") \
                    % cells[n][j]
    for n in names:
        rows[n] = n + " & " + " & ".join(cells[n]) + " \\\\"
    return rows


def build_structure():
    rows = {}
    for k, name in MAIN_ORDER:
        s = RES["main"].get(k)
        lk = RES["leak"].get(k, {})
        if not s:
            continue
        rows[name] = " & ".join([name, f(s.get("ssim_edge")), f(s.get("ssm_c")),
                                 f(s.get("ssc")), f(s.get("dino_copy")),
                                 f(lk.get("ls"))]) + " \\\\"
    nf = RES.get("leak_noise_floor", {})
    if nf:
        rows["Noise floor (same reference, different seed)"] = \
            "Noise floor (same reference, different seed) & -- & -- & -- & -- & " + \
            f(nf.get("ls")) + " \\\\"
    return rows


def build_stats():
    rows = {}
    for b, name in [("gatys", "Gatys"), ("diffusest", "DiffuseST"),
                    ("styleid", "StyleID"), ("zstar", "Z*")]:
        d = RES["stats"].get(b)
        if not d:
            continue
        cells = []
        for key in ("lpips", "ssm_c", "ssc"):
            x = d.get(key)
            if not x:
                cells.append("-- & --")
            else:
                cells.append(f"{x['delta']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] & "
                             + ptex(x["p"]))
        rows[name] = name + " & " + " & ".join(cells) + " \\\\"
    fr = RES.get("friedman", {}).get("lpips")
    if fr:
        rows["Friedman (all methods)"] = (
            "Friedman (all methods) & \\multicolumn{6}{c}{$\\chi^2=%s$, p=%s, "
            "$n=%d$ pairs} \\\\" % (f(fr["chi2"], 2), ptex(fr["p"]), fr["n"]))
    return rows


def build_leak():
    rows = {}
    for k, name in [("gatys", "Gatys"), ("diffusest", "DiffuseST"),
                    ("styleid", "StyleID"), ("zstar", "Z*"),
                    ("ours_noquant", "Ours"), ("ours", "Ours (prototype path)")]:
        lk = RES["leak"].get(k)
        if not lk:
            continue
        rows[name] = " & ".join([name, f(lk.get("ssc_orig")), f(lk.get("ssc_perm")),
                                 f(lk.get("ls_ssc")), f(lk.get("lpips_c_orig")),
                                 f(lk.get("lpips_c_perm"))]) + " \\\\"
    nf = RES.get("leak_noise_floor", {})
    if nf:
        rows["Noise floor (same reference, different seed)"] = (
            "Noise floor (same reference, different seed) & \\multicolumn{5}{c}{"
            + f(nf.get("ls")) + " (LPIPS between two runs)} \\\\")
    return rows


LEAKNORM_ROWS = [("gatys", "Gatys"),
                 ("diffusest", "DiffuseST"),
                 ("styleid", "StyleID"),
                 ("zstar", "Z*"),
                 ("noquant", "Ours"),
                 ("ours", "Ours (prototype path)")]


def build_leaknorm():
    rows = {}
    for stem, name in LEAKNORM_ROWS:
        d = RES.get("leaknorm", {}).get(stem)
        if not d:
            continue
        ci = d.get("ratio_ci")
        ci_s = "[%.3f, %.3f]" % (ci[0], ci[1]) if ci else "--"
        rows[name] = " & ".join([name, f(d.get("ls")), f(d.get("sf")),
                                 f(d.get("ratio")), ci_s]) + " \\\\"
    nf = RES.get("leak_noise_floor", {})
    if nf:
        rows["Noise floor (same reference, different seed)"] = (
            "Noise floor (same reference, different seed) & " + f(nf.get("ls"))
            + " & -- & -- & -- \\\\")
    return rows


BUDGET_ROWS = [("noquant", "$HW$ (hard injection)", "none", "yes"),
               ("budget_random", "$32$", "random sample", "yes"),
               ("budget_pool", "$32$", "average pooling", "yes"),
               ("full", "$32$", "clustering", "yes"),
               ("noquant_no_rgsa", "$HW$ (hard injection)", "none", "no"),
               ("no_rgsa", "$32$", "clustering", "no")]


def build_budget():
    rows = {}
    for v, tok, agg, rgsa in BUDGET_ROWS:
        s = RES["abl"].get(v)
        if not s:
            continue
        # the three leading cells identify the row: two variants share the token count
        # and the aggregation rule and differ only in the anchoring column
        rows[tok + " & " + agg + " & " + rgsa] = " & ".join([
            tok, agg, rgsa, f(s.get("artfid_style_pool"), 2), f(s.get("lpips")),
            f(s.get("style_loss"), 2, 1e-6), f(s.get("ssm_c")), f(s.get("ls"))]) + " \\\\"
    return rows


def build_nsweep():
    rows = {}
    for N in (4, 8, 16, 32, 64):
        d = RES["nsweep"].get(str(N))
        if not d:
            continue
        rows[str(N)] = " & ".join([
            str(N),
            "%s (%s)" % (f(d.get("artfid_style_pool"), 2),
                         f(d.get("artfid_style_pool_std"), 2)),
            "%s (%s)" % (f(d.get("ssm_c")), f(d.get("ssm_c_std"))),
            f(d.get("ls"))]) + " \\\\"
    return rows


ABL_ROWS = [("noquant", "Ours"),
            ("full", "Ours (prototype path)"),
            ("noquant_no_rgsa", "Ours, w/o RGSA ($\\beta=0$)"),
            ("no_rgsa", "Ours (prototype path), w/o RGSA ($\\beta=0$)"),
            ("no_conv", "Ours (prototype path), w/o conv residual injection"),
            ("N4", "$N=4$"), ("N8", "$N=8$"), ("N16", "$N=16$"), ("N64", "$N=64$"),
            ("beta0.2", "$\\beta=0.2$"), ("beta0.4", "$\\beta=0.4$"),
            ("beta0.8", "$\\beta=0.8$"), ("beta1.0", "$\\beta=1.0$"),
            ("layers_low", "layers \\texttt{up\\_blocks[1]} only ($16\\times16$)"),
            ("layers_mid", "layers \\texttt{up\\_blocks[2]} only ($32\\times32$)"),
            ("layers_high", "layers \\texttt{up\\_blocks[3]} only ($64\\times64$)")]


def build_ablation():
    rows, vals = {}, {}
    for v, name in ABL_ROWS:
        s = RES["abl"].get(v)
        if not s:
            continue
        vals[name] = [s.get("artfid_style_pool"), s.get("lpips"),
                      s.get("style_loss"), s.get("ls")]
    names = list(vals)
    cells = {n: [f(vals[n][0], 2), f(vals[n][1]), f(vals[n][2], 2, 1e-6),
                 f(vals[n][3])] for n in names}
    for j in range(4):
        ranked = sorted([(num(vals[n][j]), n) for n in names if num(vals[n][j]) is not None])
        for rank, (_, n) in enumerate(ranked[:1]):
            cells[n][j] = "\\textbf{%s}" % cells[n][j]
    for n in names:
        rows[n] = n + " & " + " & ".join(cells[n]) + " \\\\"
    return rows


def build_runtime():
    rows = {}
    t = RES["time"]
    inv_blip = t.get("blip_inversion_s")
    for k, name in [("gatys", "Gatys"), ("diffusest", "DiffuseST"),
                    ("styleid", "StyleID"), ("zstar", "Z*"), ("ours_noquant", "Ours"),
                    ("ours", "Ours (prototype path)")]:
        d = t.get(k)
        if not d:
            continue
        if k == "gatys":
            inv = "not required"
        elif k == "styleid":
            inv = "included"
        elif k == "zstar":
            inv = f(d.get("inversion_s"), 1)
        else:
            inv = f(inv_blip if inv_blip is not None else d.get("inversion_s"), 1)
        rows[name] = " & ".join([name, "yes", inv, f(d.get("time_s"), 2),
                                 f(d.get("peak_mem_gb"), 2)]) + " \\\\"
    st = t.get("ours_stages")
    if st:
        rows["Prototype path: denoising with clustering"] = \
            "Prototype path: denoising with clustering & -- & -- & %s & -- \\\\" % f(st["denoise"], 2)
        rows["Ours: decoding"] = \
            "Ours: decoding & -- & -- & %s & -- \\\\" % f(st["decode"], 2)
    return rows


def build_tuning():
    rows = {}
    tune = RES.get("tune", {})

    def best(prefix):
        cand = [(v.get("artfid_style_pool"), k) for k, v in tune.items()
                if k.startswith(prefix) and v.get("artfid_style_pool") is not None]
        if not cand:
            return None
        return min(cand)[1]

    spec = [("DiffuseST & injection-step ratio $\\alpha$ & "
             "\\{0.2,0.4,0.6,0.8,1.0\\}", "tune2_diffusest_a", "$\\alpha="),
            ("StyleID & attention temperature $\\tau$ & \\{1.0,1.25,1.5,2.0\\}",
             "tune_styleid_tau", "$\\tau="),
            ("Z* & reweighting start step & \\{2,5,10,15\\}",
             "tune_zstar_ss", "$s=")]
    for key, prefix, label in spec:
        tag = best(prefix)
        if tag is None:
            continue
        val = tag[len(prefix):]
        rows[key] = key + " & " + label + val + "$ \\\\"
    return rows


def build_study():
    rows = {}
    if not STUDY:
        return rows
    for r in STUDY.get("rows", []):
        key = r["baseline"] + " & " + r["criterion"]
        rows[key] = " & ".join([
            r["baseline"], r["criterion"], str(r["comparisons"]),
            str(r["responses"]), str(r["ties"]),
            "%.1f" % r["ours_pct"],
            "[%.1f, %.1f]" % (r["ci_lo"], r["ci_hi"]),
            ptex(r.get("p_wilcoxon"))]) + " \\\\"
    return rows


# --------------------------------------------------------------------- inline
def inline_replacements():
    out = {}
    ours = RES["main"].get("ours", {})
    noq = RES["main"].get("ours_noquant", {})
    dif = RES["main"].get("diffusest", {})
    t = RES.get("time", {})
    t_ours = t.get("ours", {}).get("time_s")
    t_noq = t.get("ours_noquant", {}).get("time_s")
    out["\\todoval{artfid_ours}"] = f(ours.get("artfid_style_pool"), 2)
    out["\\todoval{time_ours}"] = f(t_ours, 2)
    out["\\todoval{artfid_noquant}"] = f(noq.get("artfid_style_pool"), 2)
    out["\\todoval{time_noquant}"] = f(t_noq, 2)
    out["\\todoval{artfid_diffusest}"] = f(dif.get("artfid_style_pool"), 2)
    out["\\todoval{time_diffusest}"] = f(t.get("diffusest", {}).get("time_s"), 2)
    out["\\todoval{ls_ours}"] = f(RES["leak"].get("ours", {}).get("ls"))
    out["\\todoval{ls_noquant}"] = f(RES["leak"].get("ours_noquant", {}).get("ls"))
    lp = RES.get("leak_paired", {}).get("ours_vs_noquant", {})
    if lp.get("diff") is not None:
        out["\\todoval{ls_diff}"] = "%+.3f" % lp["diff"]
    ci = lp.get("ci95")
    if ci:
        out["\\todoval{ls_ci}"] = "[%+.3f, %+.3f]" % (ci[0], ci[1])
    out["\\todoval{ls_noise}"] = f(RES.get("leak_noise_floor", {}).get("ls"))
    out["\\todoval{lsn_ours}"] = f(RES.get("leaknorm", {}).get("ours", {}).get("ratio"))
    out["\\todoval{lsn_noquant}"] = f(RES.get("leaknorm", {}).get("ours_noquant", {})
                                    .get("ratio"))
    if t_ours is not None and t_noq is not None:
        out["\\todoval{quant_cost}"] = f(t_ours - t_noq, 2)
    return out


KEYCELLS = {"table:quantitative": 1, "table:structure": 1, "table:stats": 1,
            "table:leak": 1, "table:leaknorm": 1, "table:budget": 3,
            "table:nsweep": 1, "table:ablation": 1, "table:runtime": 1,
            "table:userstudy": 2, "table:tuning": 3}

BUILDERS = {"table:quantitative": build_quantitative,
            "table:structure": build_structure,
            "table:stats": build_stats,
            "table:leak": build_leak,
            "table:leaknorm": build_leaknorm,
            "table:budget": build_budget,
            "table:nsweep": build_nsweep,
            "table:ablation": build_ablation,
            "table:runtime": build_runtime,
            "table:tuning": build_tuning,
            "table:userstudy": build_study}


def main():
    lines = open(TEX, encoding="utf-8").read().split("\n")
    cur, table = None, None
    for i, ln in enumerate(lines):
        m = re.search(r"\\label\{(table:[a-z]+)\}", ln)
        if m:
            cur = m.group(1)
            # tables whose body is generated elsewhere (e.g. \input{tradeoff.tex})
            # have no builder here and are left untouched
            table = BUILDERS[cur]() if cur in BUILDERS else None
            if table is None:
                cur = None
            continue
        if ln.strip().startswith("\\end{tabular}"):
            cur = None
            continue
        if cur and "\\todoval{" in ln:
            cells = ln.split("&")
            key = "&".join(cells[:KEYCELLS[cur]]).strip()
            new = table.get(key)
            if new:
                lines[i] = new
            else:
                MISS.append((cur, key))
    text = "\n".join(lines)
    for k, v in inline_replacements().items():
        if v == "--":
            MISS.append(("inline", k))
            continue
        text = text.replace(k, v)
    open(OUT, "w", encoding="utf-8").write(text)
    left = text.count("\\todoval{")
    print("[fill] wrote", OUT, "remaining placeholders:", left)
    for m in MISS:
        print("[miss]", m)


if __name__ == "__main__":
    main()
