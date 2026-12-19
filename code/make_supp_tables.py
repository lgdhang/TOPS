"""Write the LaTeX table fragments of the supplementary material.

usage: python make_supp_tables.py [outdir]

Reads  /root/autodl-tmp/metrics/results.json, /root/autodl-tmp/metrics/*.json|csv,
       /root/autodl-tmp/out/hm/*/*.json and writes supp_tables_*.tex.
A value that has not been measured is written as ``--``; nothing is invented.
"""

import csv
import glob
import json
import os
import sys

import numpy as np

MET = "/root/autodl-tmp/metrics"
OUT = "/root/autodl-tmp/out"
DEST = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/supp"
os.makedirs(DEST, exist_ok=True)

RES = json.load(open(os.path.join(MET, "results.json"), encoding="utf-8"))


def f(v, nd=3, scale=1.0):
    try:
        v = float(v) * scale
    except (TypeError, ValueError):
        return "--"
    if not np.isfinite(v):
        return "--"
    return f"{v:.{nd}f}"


def load_json(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return None


def load_csv(tag):
    p = os.path.join(MET, tag + ".csv")
    if not os.path.exists(p):
        return []
    return list(csv.DictReader(open(p, encoding="utf-8")))


def write(name, text):
    with open(os.path.join(DEST, name), "w", encoding="utf-8") as fh:
        fh.write(text)
    print("[supp] wrote", name)


def col(rows, key):
    return np.array([float(r[key]) for r in rows if r.get(key) not in (None, "")])


# ------------------------------------------------------------------ tuning grid
def tuning():
    tune = RES.get("tune", {})
    groups = [("DiffuseST", "tune2_diffusest_a", "$\\alpha="),
              ("StyleID", "tune_styleid_tau", "$\\tau="),
              ("Z*", "tune_zstar_s", "$s="),
              ("Ours", "tune_ours_beta", "$\\beta=")]
    lines = ["\\begin{table}[htbp]", "\\centering",
             "\\caption{Full results of the hyper-parameter grids on the 50-pair "
             "validation subset. The Fr\\'echet distances are computed against the 100 "
             "held-out style images. The configuration selected for the main table is "
             "marked with $\\star$.}", "\\label{tab:grid}", "\\small",
             "\\begin{tabular}{llrrrrrr}", "\\toprule",
             "Method & Value & ArtFID $\\downarrow$ & FID $\\downarrow$ & LPIPS "
             "$\\downarrow$ & SSM-C $\\uparrow$ & SSC $\\downarrow$ & CLIP-style "
             "$\\uparrow$ \\\\", "\\midrule"]
    for method, prefix, label in groups:
        cand = [(v.get("artfid_style_pool"), k) for k, v in tune.items()
                if k.startswith(prefix) and v.get("artfid_style_pool") is not None]
        if not cand:
            continue
        best = min(cand)[1]
        # the Z* keys carry a second "s" (tune_zstar_ss2), which is not part of the value
        suffix = lambda x: x[len(prefix):].lstrip("s")
        for k in sorted([k for k in tune if k.startswith(prefix)],
                        key=lambda x: float(suffix(x))):
            v = tune[k]
            val = label + suffix(k) + "$"
            if k == best:
                val += " $\\star$"
            lines.append(" & ".join([
                method, val, f(v.get("artfid_style_pool"), 2),
                f(v.get("fid_art_style_pool"), 2), f(v.get("lpips")),
                f(v.get("ssm_c")), f(v.get("ssc")), f(v.get("clip_style"))]) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}", "\\end{table}"]
    write("supp_tables_tuning.tex", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ layer table
DEC_IDX = {(1, 0): 3, (1, 1): 4, (1, 2): 5, (2, 0): 6, (2, 1): 7, (2, 2): 8,
           (3, 0): 9, (3, 1): 10, (3, 2): 11}
RES_OF = {1: "$16\\times16$", 2: "$32\\times32$", 3: "$64\\times64$"}


def layers():
    lines = ["\\begin{table}[htbp]", "\\centering",
             "\\caption{Per-layer attention diagnostics of the eight injected decoder "
             "self-attention modules, measured at $t=480$ of the 50-step schedule on "
             "the first test pair. \\emph{Proto} is the prototype injection of Eq.~(5) "
             "and \\emph{Hard} the hard injection of Eq.~(3). $H$ is the mean over "
             "queries of the key-axis entropy divided by $\\log n_{\\mathrm{key}}$, and "
             "$I_{\\mathrm{attn}}$ and $I_{\\mathrm{ent}}$ are Moran's $I$ of the "
             "attention and entropy maps over the query grid.}",
             "\\label{tab:layers}", "\\small",
             "\\begin{tabular}{llrrrrrr}", "\\toprule",
             "Module & Variant & Decoder idx & Grid & $n_q$ & $n_k$ & $H$ & "
             "$I_{\\mathrm{attn}}$ \\\\", "\\midrule"]
    any_row = False
    for up in (1, 2, 3):
        for blk in (0, 1, 2):
            if (up, blk) not in DEC_IDX:
                continue
            tag = "L%d_%d_t480" % (up, blk)
            for variant, d in (("Proto", os.path.join(OUT, "hm", "ours")),
                               ("Hard", os.path.join(OUT, "hm", "noquant"))):
                js = load_json(os.path.join(d, "%s_%s.json" % ("ours" if variant == "Proto"
                                                                else "noquant", tag)))
                if js is None:
                    js = load_json(os.path.join(d, tag + ".json"))
                if js is None:
                    continue
                any_row = True
                lines.append(" & ".join([
                    "\\texttt{up\\_blocks[%d].attentions[%d]}" % (up, blk), variant,
                    str(DEC_IDX[(up, blk)]), RES_OF[up], str(js.get("n_query")),
                    str(js.get("n_key")),
                    f(js.get("mean_key_entropy_normalised")),
                    f(js.get("morans_i_attn"), 4)]) + " \\\\")
        lines.append("\\midrule")
    if not any_row:
        lines.append("\\multicolumn{8}{c}{not measured yet} \\\\")
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}", "\\end{table}"]
    write("supp_tables_layers.tex", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ leak table
def leak():
    order = [("gatys", "Gatys"), ("diffusest", "DiffuseST"), ("styleid", "StyleID"),
             ("zstar", "Z*"), ("ours_noquant", "Ours (w/o quantization)"),
             ("ours", "Ours")]
    lines = ["\\begin{table}[htbp]", "\\centering",
             "\\caption{Full results of the layout-sensitivity experiment on the "
             "first 50 pairs of the leakage subset, which is the subset reported in "
             "the manuscript. Every pair contributes two measurements, one "
             "per permutation. $\\mathrm{SSC}_{\\mathrm{orig}}$ and "
             "$\\mathrm{SSC}_{\\mathrm{perm}}$ are the correlations with the "
             "self-similarity matrix of the original reference for the run with the "
             "original and with the permuted reference.}",
             "\\label{tab:leakfull}", "\\small",
             "\\begin{tabular}{llrrrrrr}", "\\toprule",
             "Method & Run & LS $\\downarrow$ & $\\mathrm{SSC}_{\\mathrm{orig}}$ "
             "$\\downarrow$ & $\\mathrm{SSC}_{\\mathrm{perm}}$ $\\downarrow$ & "
             "$\\Delta$SSC & LPIPS$_c$ orig & LPIPS$_c$ perm \\\\", "\\midrule"]
    for key, name in order:
        js = load_json(os.path.join(MET, "leak50_%s.json" % key))
        rows = load_csv("leak50_%s" % key)
        if js is None:
            continue
        per = js.get("per_permutation", {})
        for i in sorted(per):
            p = per[i]
            sub = [r for r in rows if str(r.get("perm")) == str(i)]
            so = f(col(sub, "ssc_orig").mean()) if sub else "--"
            sp = f(col(sub, "ssc_perm").mean()) if sub else "--"
            lines.append(" & ".join([
                name, "permutation %s" % (int(i) + 1), f(p.get("ls_lpips_mean")),
                so, sp, f(p.get("ls_ssc_mean")), f(p.get("lpips_content_orig")),
                f(p.get("lpips_content_perm"))]) + " \\\\")
        d = RES.get("leak", {}).get(key, {})
        lines.append(" & ".join([name, "mean", f(d.get("ls")), f(d.get("ssc_orig")),
                                 f(d.get("ssc_perm")), f(d.get("ls_ssc")),
                                 f(d.get("lpips_c_orig")), f(d.get("lpips_c_perm"))])
                     + " \\\\")
        lines.append("\\midrule")
    nf = RES.get("leak_noise_floor")
    if nf:
        lines.append("Noise floor & identical reference, 2 seeds & %s & -- & -- & -- & "
                     "-- & -- \\\\" % f(nf.get("ls")))
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}", "\\end{table}"]
    write("supp_tables_leak.tex", "\n".join(lines) + "\n")

    # ---- the 100-pair values of the BLIP-Diffusion based methods ----
    l2 = ["\\begin{table}[htbp]", "\\centering",
          "\\caption{Layout sensitivity on the complete 100-pair leakage subset, "
          "which is available for the BLIP-Diffusion based methods only. The "
          "manuscript reports the first 50 pairs for every method; the values below "
          "show that the subset is representative.}",
          "\\label{tab:leak100}", "\\small",
          "\\begin{tabular}{lrrr}", "\\toprule",
          "Method & LS $\\downarrow$ & $\\Delta$SSC & pairs \\\\", "\\midrule"]
    any_row = False
    for key, name in order:
        d = RES.get("leak100", {}).get(key)
        if not d:
            continue
        any_row = True
        l2.append(" & ".join([name, f(d.get("ls")), f(d.get("ls_ssc")),
                              str(d.get("n"))]) + " \\\\")
    nf100 = load_json(os.path.join(MET, "leak_noise_floor.json"))
    if nf100:
        any_row = True
        l2.append("Noise floor & %s & -- & %s \\\\" % (f(nf100.get("ls_lpips_mean")),
                                                     str(nf100.get("n_pairs"))))
    if any_row:
        l2[-1] = "\\bottomrule"
        l2 += ["\\end{tabular}", "\\end{table}"]
        write("supp_tables_leak100.tex", "\n".join(l2) + "\n")


# ------------------------------------------------------------------ budget table
def budget():
    order = [("noquant", "$HW$ (hard injection)", "none", "yes"),
             ("budget_random", "$32$", "random sample", "yes"),
             ("budget_pool", "$32$", "average pooling", "yes"),
             ("full", "$32$", "clustering (ours)", "yes"),
             ("noquant_no_rgsa", "$HW$ (hard injection)", "none", "no"),
             ("no_rgsa", "$32$", "clustering (ours)", "no")]
    lines = ["\\begin{table}[htbp]", "\\centering",
             "\\caption{Full results of the same-budget controls on the 100-pair "
             "ablation subset. LS is measured on the first 50 pairs of the leakage "
             "subset with two permutations.}",
             "\\label{tab:budgetfull}", "\\footnotesize",
             "\\setlength{\\tabcolsep}{3.5pt}",
             "\\begin{tabular}{lllrrrrrrrr}", "\\toprule",
             "Tokens & Aggregation & RGSA & ArtFID & LPIPS & Style loss & SSIM-edge & "
             "SSM-C & SSC & DINO-copy & LS \\\\",
             "\\midrule"]
    for v, tok, agg, rgsa in order:
        s = RES.get("abl", {}).get(v)
        if not s:
            continue
        lines.append(" & ".join([
            tok, agg, rgsa, f(s.get("artfid_style_pool"), 2),
            f(s.get("lpips")),
            f(s.get("style_loss"), 2, 1e-6),
            f(s.get("ssim_edge")), f(s.get("ssm_c")), f(s.get("ssc")),
            f(s.get("dino_copy")), f(s.get("ls"))]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("supp_tables_budget.tex", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ sweeps
def sweep():
    lines = ["\\begin{table}[htbp]", "\\centering",
             "\\caption{Prototype-count sweep on the 50-pair validation subset. Every "
             "cell is the mean over three sampling seeds, with the standard deviation "
             "in parentheses. LS is measured on the first 50 pairs of the leakage "
             "subset with two permutations and a single seed. The runtime is not "
             "reported for this sweep, because the sweep was executed while other jobs "
             "shared the GPU and its timings are therefore not comparable with the "
             "dedicated measurement of Table~11 of the manuscript.}",
             "\\label{tab:nsweepfull}", "\\small",
             "\\begin{tabular}{lrrrrrr}", "\\toprule",
             "$N$ & ArtFID & FID & LPIPS & SSM-C & SSC & LS \\\\",
             "\\midrule"]
    for N in (4, 8, 16, 32, 64):
        d = RES.get("nsweep", {}).get(str(N))
        if not d:
            continue
        lines.append(" & ".join([
            str(N),
            "%s (%s)" % (f(d.get("artfid_style_pool"), 2),
                         f(d.get("artfid_style_pool_std"), 2)),
            "%s (%s)" % (f(d.get("fid_art_style_pool"), 2),
                         f(d.get("fid_art_style_pool_std"), 2)),
            "%s (%s)" % (f(d.get("lpips")), f(d.get("lpips_std"))),
            "%s (%s)" % (f(d.get("ssm_c")), f(d.get("ssm_c_std"))),
            f(d.get("ssc")), f(d.get("ls"))]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", "",
              "\\begin{table}[htbp]", "\\centering",
              "\\caption{Anchoring-factor sweep on the 100-pair ablation subset.}",
              "\\label{tab:betafull}", "\\small",
              "\\begin{tabular}{lrrrrrrr}", "\\toprule",
              "$\\beta$ & ArtFID & FID & LPIPS & SSM-C & SSC & DINO-copy & LS \\\\",
              "\\midrule"]
    for v, lab in [("full", "0.6 (default)"), ("beta0.2", "0.2"), ("beta0.4", "0.4"),
                   ("beta0.8", "0.8"), ("beta1.0", "1.0")]:
        s = RES.get("abl", {}).get(v)
        if not s:
            continue
        lines.append(" & ".join([
            lab, f(s.get("artfid_style_pool"), 2), f(s.get("fid_art_style_pool"), 2),
            f(s.get("lpips")), f(s.get("ssm_c")), f(s.get("ssc")),
            f(s.get("dino_copy")), f(s.get("ls"))]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("supp_tables_sweep.tex", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ interpolation
def interp():
    js = load_json(os.path.join(MET, "interp.json"))
    jh = load_json(os.path.join(MET, "interp_hungarian.json"))
    lines = ["\\begin{table}[htbp]", "\\centering",
             "\\caption{Quantitative behaviour of the style interpolation on the "
             "4-pair interpolation subset. $\\alpha=1$ is the single-style result of "
             "Style~1 and $\\alpha=0$ the single-style result of Style~2. The first "
             "block is the default form, which mixes the two prototype attention "
             "outputs and needs no correspondence between the two prototype sets; the "
             "second block is the diagnostic variant that aligns the two prototype sets "
             "with the Hungarian algorithm on the cosine distance between the key "
             "centroids, applies the same assignment to the value centroids and "
             "interpolates the aligned prototypes, whose endpoints coincide with the "
             "default form. The style loss is reported in units of $10^6$.}",
             "\\label{tab:interp}", "\\small",
             "\\begin{tabular}{lrrrrrr}", "\\toprule",
             "$\\alpha$ & Style loss (Style 1) & Style loss (Style 2) & CLIP-style "
             "(Style 1) & CLIP-style (Style 2) & LPIPS$_c$ & SSM-C \\\\",
             "\\midrule"]
    if js:
        for a in sorted(js, key=lambda x: -float(x)):
            v = js[a]
            lines.append(" & ".join([
                a, f(v.get("style_loss_1"), 2, 1e-6), f(v.get("style_loss_2"), 2, 1e-6),
                f(v.get("clip_style_1")), f(v.get("clip_style_2")), f(v.get("lpips")),
                f(v.get("ssm_c"))]) + " \\\\")
    else:
        lines.append("\\multicolumn{7}{c}{not measured yet} \\\\")
    lines.append("\\midrule")
    lines.append("\\multicolumn{7}{l}{\\emph{diagnostic: Hungarian-matched prototypes}} \\\\")
    if jh:
        for a in sorted(jh, key=lambda x: -float(x)):
            v = jh[a]
            lines.append(" & ".join([
                a, f(v.get("style_loss_1"), 2, 1e-6), f(v.get("style_loss_2"), 2, 1e-6),
                f(v.get("clip_style_1")), f(v.get("clip_style_2")), f(v.get("lpips")),
                f(v.get("ssm_c"))]) + " \\\\")
    else:
        lines.append("\\multicolumn{7}{c}{not measured yet} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("supp_tables_interp.tex", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ runtime
def runtime():
    t = RES.get("time", {})
    order = [("gatys", "Gatys"), ("diffusest", "DiffuseST"), ("styleid", "StyleID"),
             ("zstar", "Z*"), ("ours_noquant", "Ours (w/o quantization)"),
             ("ours", "Ours")]
    lines = ["\\begin{table}[htbp]", "\\centering",
             "\\caption{Runtime, reference inversion and peak memory, measured on the "
             "20-pair timing subset with the GPU otherwise idle. The inversion of the "
             "two references is a cached preprocessing step for the BLIP-Diffusion "
             "methods and is reported separately; StyleID performs its inversion inside "
             "the generation call.}",
             "\\label{tab:timefull}", "\\small",
             "\\begin{tabular}{lrrrr}", "\\toprule",
             "Method & Inversion (s/pair) & Generation (s/pair) & Peak memory (GB) & "
             "Pairs \\\\",
             "\\midrule"]
    for k, name in order:
        d = t.get(k)
        if not d or d.get("time_s") is None:
            continue
        inv = "not required" if k == "gatys" else \
              "included" if k == "styleid" else f(d.get("inversion_s"), 1)
        lines.append(" & ".join([name, inv, f(d.get("time_s"), 2),
                                 f(d.get("peak_mem_gb"), 2), "20"]) + " \\\\")
    zi = t.get("zstar_inversion")
    if zi:
        lines.append("\\multicolumn{5}{l}{\\small Z* inversion split: content null-text "
                     "%s\\,s (n=%s), style DDIM %s\\,s (n=%s)} \\\\" %
                     (f(zi.get("content"), 1), zi.get("n_content"),
                      f(zi.get("style"), 1), zi.get("n_style")))
    st = t.get("ours_stages")
    if st:
        lines.append("\\multicolumn{5}{l}{\\small Ours stage split: inversion %s\\,s, "
                     "denoising with clustering %s\\,s, decoding %s\\,s} \\\\" %
                     (f(st.get("inversion"), 2), f(st.get("denoise"), 2),
                      f(st.get("decode"), 2)))
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("supp_tables_time.tex", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ study
def study():
    js = load_json(os.path.join(MET, "study.json"))
    lines = ["\\begin{table}[htbp]", "\\centering",
             "\\caption{User study accounting and results. The confidence interval is "
             "a cluster bootstrap over participants and $p$ is a Wilcoxon signed-rank "
             "test on the participant-level proportions against 50\\%.}",
             "\\label{tab:studyfull}", "\\small",
             "\\begin{tabular}{llrrrrrr}", "\\toprule",
             "Baseline & Criterion & Comparisons & Responses & Ties & Ours (\\%) & "
             "95\\% CI & $p$ \\\\",
             "\\midrule"]
    if js:
        for r in js.get("rows", []):
            pw = r.get("p_wilcoxon")
            lines.append(" & ".join([
                r["baseline"], r["criterion"], str(r["comparisons"]),
                str(r["responses"]), str(r["ties"]), "%.1f" % r["ours_pct"],
                "[%.1f, %.1f]" % (r["ci_lo"], r["ci_hi"]),
                ("$<10^{-4}$" if pw is not None and pw < 1e-4
                 else ("%.4f" % pw if pw is not None else "--"))]) + " \\\\")
    else:
        lines.append("\\multicolumn{8}{c}{the study has not been run yet} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("supp_tables_study.tex", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ extra
def extra():
    order = [("gatys", "Gatys"), ("diffusest", "DiffuseST"), ("styleid", "StyleID"),
             ("zstar", "Z*"), ("ours_noquant", "Ours (w/o quantization)"),
             ("ours", "Ours")]
    lines = ["\\begin{table}[htbp]", "\\centering",
             "\\caption{Additional numbers computed with the same protocol: the "
             "Fr\\'echet distance on the ImageNet Inception-V3 features, the "
             "CLIP-content score, and the per-genre means of the two structure "
             "measures on the 500-pair test set.}",
             "\\label{tab:extra}", "\\footnotesize",
             "\\begin{tabular}{lrrrrrr}", "\\toprule",
             "Method & FID (Inception-V3) & CLIP-content & SSM-C (Impr.) & SSM-C "
             "(Post-Impr.) & SSM-C (Expr.) & SSM-C (Abstr.) \\\\",
             "\\midrule"]
    genres = ["impressionism", "post_impressionism", "expressionism",
              "abstract_expressionism", "surrealism"]
    for k, name in order:
        s = RES.get("main", {}).get(k)
        rows = load_csv("main_%s" % k)
        if not s:
            continue
        cells = [name, f(s.get("fid_inception_style_pool"), 2),
                 f(s.get("clip_content"))]
        for g in genres[:4]:
            sub = [r for r in rows if r.get("genre") == g]
            cells.append(f(col(sub, "ssm_c").mean()) if sub else "--")
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("supp_tables_extra.tex", "\n".join(lines) + "\n")


if __name__ == "__main__":
    tuning()
    layers()
    leak()
    budget()
    sweep()
    interp()
    runtime()
    study()
    extra()
    print("[supp] done ->", DEST)
