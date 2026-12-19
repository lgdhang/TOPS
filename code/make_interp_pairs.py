"""Build the pair list for the style-interpolation experiment.

Each row pairs one content image with *two* references (``style`` and ``style2``) from
two different genres, so that the interpolation figure shows a different style pair per
row.  The two references are kept as separate streams by the model (each one keeps its
own prototypes), which is why no prototype matching is needed -- see Section 4.5 of the
manuscript.
"""

import argparse
import csv
import os


def genre_of(stem, genres):
    for g in sorted(genres, key=len, reverse=True):
        if stem.startswith(g):
            return g
    return "art"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="/root/autodl-tmp/bench/pairs_main.csv")
    ap.add_argument("--out", default="/root/autodl-tmp/bench/pairs_interp.csv")
    ap.add_argument("--n_content", type=int, default=4)
    ap.add_argument("--genres", default="impressionism,post_impressionism,expressionism,"
                                        "abstract_expressionism,surrealism")
    args = ap.parse_args()

    genres = args.genres.split(",")
    rows = list(csv.DictReader(open(args.pairs, encoding="utf-8")))

    # first style of every genre, in genre order
    by_genre = {}
    for r in rows:
        stem = os.path.splitext(os.path.basename(r["style"]))[0]
        g = genre_of(stem, genres)
        by_genre.setdefault(g, r["style"])

    contents = []
    for r in rows:
        if r["content"] not in contents:
            contents.append(r["content"])
        if len(contents) >= args.n_content:
            break

    gl = [g for g in genres if g in by_genre]
    out = []
    for i, c in enumerate(contents):
        g1 = gl[i % len(gl)]
        g2 = gl[(i + 2) % len(gl)]
        s1, s2 = by_genre[g1], by_genre[g2]
        pid = (os.path.splitext(os.path.basename(c))[0] + "__"
               + os.path.splitext(os.path.basename(s1))[0] + "__"
               + os.path.splitext(os.path.basename(s2))[0])
        out.append({"pair_id": pid, "content": c, "style": s1, "style2": s2})

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "content", "style", "style2"])
        w.writeheader()
        w.writerows(out)
    print(f"wrote {len(out)} interpolation pairs -> {args.out}")
    for r in out:
        print(" ", r["pair_id"])


if __name__ == "__main__":
    main()
