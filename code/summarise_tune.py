import csv
import glob
import os

rows = []
for f in sorted(glob.glob("/root/autodl-tmp/metrics/tune_diffusest_a*.csv")):
    a = os.path.basename(f).split("_a")[-1].replace(".csv", "")
    rs = list(csv.DictReader(open(f, encoding="utf-8")))
    n = len(rs)
    m = {k: sum(float(r[k]) for r in rs) / n for k in
         ("lpips", "content_loss", "style_loss", "clip_content", "clip_style",
          "ssim_edge", "ssm_c", "ssc", "dino_copy")}
    rows.append((a, n, m))

print(f"{'alpha':>6} {'n':>4} {'lpips':>7} {'sty_loss':>9} {'clip_c':>7} {'clip_s':>7} "
      f"{'ssim_e':>7} {'ssm_c':>7} {'ssc':>7} {'dino':>7}")
for a, n, m in rows:
    print(f"{a:>6} {n:>4} {m['lpips']:>7.4f} {m['style_loss']:>9.5f} {m['clip_content']:>7.4f} "
          f"{m['clip_style']:>7.4f} {m['ssim_edge']:>7.4f} {m['ssm_c']:>7.4f} {m['ssc']:>7.4f} "
          f"{m['dino_copy']:>7.4f}")
