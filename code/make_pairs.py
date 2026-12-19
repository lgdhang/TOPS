"""Build the public benchmark used by the revision.

Content  : MS-COCO val2017 (public), fixed seed.
Style    : WikiArt, five genres x five images (four for the test set, one held out
           for the validation subset).
All images are resized so that the shorter side is 512 and centre-cropped to 512x512,
so that every compared method sees identical inputs.

Outputs
-------
bench/content/*.jpg          25 test + 10 validation content images
bench/style/*.jpg            20 test + 5 validation style images
bench/style_perm1|2/*.jpg    patch-permuted copies of the 20 test styles
bench/pairs_main.csv         25 x 20 = 500 test pairs
bench/pairs_val.csv          10 x 5  = 50 validation pairs (disjoint images)
bench/pairs_leak_orig.csv    100 pairs for the layout-sensitivity experiment
bench/pairs_leak_perm1.csv   same content/style, permuted style reference
bench/pairs_leak_perm2.csv   same content/style, second permutation
bench/manifest.json          full provenance of the selection
"""

import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

# NOTE: the two helpers below are duplicated from preprocess_style.py on purpose, so
# that building the benchmark does not require torch to be importable.


def load_square(image_path, size=512):
    """Resize the shorter side to `size` and centre-crop to size x size."""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    nw, nh = max(size, int(round(w * s))), max(size, int(round(h * s)))
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - size) // 2, (nh - size) // 2
    return img.crop((left, top, left + size, top + size))


def permute_patches(img, grid=8, seed=0):
    """Permute the patches of a grid x grid partition of the image."""
    rng = np.random.RandomState(seed)
    w, h = img.size
    pw, ph = w // grid, h // grid
    patches = []
    for i in range(grid):
        for j in range(grid):
            box = (j * pw, i * ph, (j + 1) * pw, (i + 1) * ph)
            patches.append(img.crop(box))
    order = rng.permutation(len(patches))
    out = Image.new("RGB", (w, h))
    for idx, p in enumerate(order):
        i, j = idx // grid, idx % grid
        out.paste(patches[p], (j * pw, i * ph))
    return out


GENRES = ["impressionism", "post_impressionism", "expressionism",
          "abstract_expressionism", "surrealism"]


def build(args):
    out = Path(args.out_dir)
    for sub in ["content", "style", "style_perm1", "style_perm2"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    # ---------------- style images -------------------------------------------------
    style_src = sorted(Path(args.style_src).glob("*"))
    by_genre = {}
    for p in style_src:
        g = p.stem.split("_")[0]
        # genre names contain underscores; match the longest known prefix
        for gg in sorted(GENRES, key=len, reverse=True):
            if p.stem.startswith(gg + "_"):
                g = gg
                break
        by_genre.setdefault(g, []).append(p)
    for g in GENRES:
        if len(by_genre.get(g, [])) < args.n_style_per_genre:
            raise SystemExit(f"genre {g} needs >={args.n_style_per_genre} images, "
                             f"found {len(by_genre.get(g, []))}")

    test_styles, val_styles = [], []
    (out / "style_pool").mkdir(parents=True, exist_ok=True)
    for gi, g in enumerate(GENRES):
        files = sorted(by_genre[g])[: args.n_style_per_genre]
        for p in files:
            load_square(p).save(out / "style_pool" / (p.stem + ".jpg"), quality=95)
        # sample the test/validation styles with a fixed seed instead of taking the
        # alphabetically first files, which would bias the benchmark towards the first
        # artists of every genre
        order = np.random.RandomState(args.seed + 1000 + gi).permutation(len(files))
        files = [files[i] for i in order]
        test_styles += files[:4]
        val_styles += files[4:5]

    style_names = []
    for p in test_styles + val_styles:
        dst = out / "style" / (p.stem + ".jpg")
        load_square(p).save(dst, quality=95)
        style_names.append((p.stem, str(dst)))

    # permuted copies of the test styles (layout destroyed, texture multiset kept)
    for i, (name, path) in enumerate(style_names[: len(test_styles)]):
        img = Image.open(path)
        permute_patches(img, grid=args.grid, seed=args.perm_seed + 1).save(
            out / "style_perm1" / f"{name}.jpg", quality=95)
        permute_patches(img, grid=args.grid, seed=args.perm_seed + 2).save(
            out / "style_perm2" / f"{name}.jpg", quality=95)

    # ---------------- content images ----------------------------------------------
    if args.coco_zip:
        import zipfile
        zf = zipfile.ZipFile(args.coco_zip)
        names = sorted(n for n in zf.namelist() if n.lower().endswith(".jpg"))
        if len(names) < args.n_content + args.n_val_content:
            raise SystemExit(f"not enough COCO images in zip: {len(names)}")
        rng = np.random.RandomState(args.seed)
        idx = rng.permutation(len(names))
        # the first n_content entries of the permutation are the test contents, the
        # next n_val_content entries are the validation contents (order preserved, so
        # that the protocol can be reproduced exactly from the seed)
        want = [int(i) for i in idx[: args.n_content + args.n_val_content]]
        src = out / "_coco_src"
        src.mkdir(parents=True, exist_ok=True)
        coco = []
        for i in want:
            member = names[i]
            dst = src / os.path.basename(member)
            if not dst.exists():
                with zf.open(member) as f, open(dst, "wb") as g:
                    g.write(f.read())
            coco.append(dst)
    else:
        coco = sorted(Path(args.coco_dir).glob("*.jpg"))
        if len(coco) < args.n_content + args.n_val_content:
            raise SystemExit(f"not enough COCO images: {len(coco)}")
        rng = np.random.RandomState(args.seed)
        idx = rng.permutation(len(coco))
    test_idx = list(range(args.n_content))
    val_idx = list(range(args.n_content, args.n_content + args.n_val_content))

    def dump(idxs, sub):
        names = []
        for i in idxs:
            src = coco[i]
            dst = out / sub / (src.stem + ".jpg")
            load_square(src).save(dst, quality=95)
            names.append((src.stem, str(dst)))
        return names

    test_contents = dump(test_idx, "content")
    val_contents = dump(val_idx, "content")

    # ---------------- pair lists ---------------------------------------------------
    def write_pairs(path, contents, styles):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["pair_id", "content", "style"])
            for cn, cp in contents:
                for sn, sp in styles:
                    w.writerow([f"{cn}__{sn}", cp, sp])

    test_style_tuples = style_names[: len(test_styles)]
    val_style_tuples = style_names[len(test_styles):]

    write_pairs(out / "pairs_main.csv", test_contents, test_style_tuples)
    write_pairs(out / "pairs_val.csv", val_contents, val_style_tuples)

    # layout-sensitivity subset: first N contents x first M styles
    leak_c = test_contents[: args.leak_contents]
    leak_s = test_style_tuples[: args.leak_styles]
    write_pairs(out / "pairs_leak_orig.csv", leak_c, leak_s)
    for k in (1, 2):
        perm = [(n, str(out / f"style_perm{k}" / f"{n}.jpg")) for n, _ in leak_s]
        write_pairs(out / f"pairs_leak_perm{k}.csv", leak_c, perm)

    manifest = {
        "seed": args.seed, "grid": args.grid, "perm_seed": args.perm_seed,
        "genres": GENRES,
        "test_contents": [n for n, _ in test_contents],
        "val_contents": [n for n, _ in val_contents],
        "test_styles": [n for n, _ in test_style_tuples],
        "val_styles": [n for n, _ in val_style_tuples],
        "n_test_pairs": len(test_contents) * len(test_style_tuples),
        "n_val_pairs": len(val_contents) * len(val_style_tuples),
        "preprocessing": "shorter side -> 512, centre crop 512x512",
        "content_source": "MS-COCO val2017",
        "style_source": "WikiArt (local copy, genre-prefixed file names)",
    }
    with open(out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: manifest[k] for k in
                      ["n_test_pairs", "n_val_pairs", "test_styles"]}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco_dir", default="")
    ap.add_argument("--coco_zip", default="")
    ap.add_argument("--style_src", required=True)
    ap.add_argument("--out_dir", default="bench")
    ap.add_argument("--n_content", type=int, default=25)
    ap.add_argument("--n_val_content", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--perm_seed", type=int, default=100)
    ap.add_argument("--leak_contents", type=int, default=10)
    ap.add_argument("--leak_styles", type=int, default=10)
    ap.add_argument("--n_style_per_genre", type=int, default=25)
    build(ap.parse_args())
