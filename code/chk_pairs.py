import csv

B = "/root/autodl-tmp/bench/"
a = {r["pair_id"] for r in csv.DictReader(open(B + "pairs_leak_orig.csv"))}
b = {r["pair_id"] for r in csv.DictReader(open(B + "pairs_main.csv"))}
c = {r["pair_id"] for r in csv.DictReader(open(B + "pairs_sub100.csv"))}
d = {r["pair_id"] for r in csv.DictReader(open(B + "pairs_val.csv"))}
e = {r["pair_id"] for r in csv.DictReader(open(B + "pairs_leak_perm1.csv"))}
f = {r["pair_id"] for r in csv.DictReader(open(B + "pairs_leak_perm2.csv"))}
print("leak_orig", len(a), "main", len(b), "overlap", len(a & b))
print("sub100", len(c), "in main", len(c & b))
print("val", len(d), "in main", len(d & b))
print("perm1", len(e), "== leak_orig", e == a, "perm2", len(f), f == a)
print("sample leak", sorted(a)[:3], "sample main", sorted(b)[:3])
