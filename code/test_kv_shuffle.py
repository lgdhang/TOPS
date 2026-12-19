"""Sanity check for the attention implementation (Reviewer 7, comment 1).

Eq. (3) of the paper is a standard cross-attention over the style tokens.  As the
reviewer points out, that expression is invariant to a joint permutation of the
style keys and values, so permutation invariance cannot be used as an argument
that the method removes spatial leakage.  We therefore use it only as an
implementation check:

  T1  a joint permutation of (K, V) leaves the attention output unchanged;
  T2  an *independent* permutation of K and V changes the output (so T1 is not
      vacuous, i.e. the test would detect a bug);
  T3  a permutation of the query tokens permutes the output rows accordingly;
  T4  the prototype quantiser returns the same prototype set (up to ordering)
      when the style tokens are permuted, because the initialisation is
      farthest-point sampling over the token multiset and the value centroids are
      cluster means;
  T5  asking for more prototypes than tokens falls back to the raw tokens;
  T6  the prototype-attention output has rank at most min(N, d) (capacity bound).

Run:  python test_kv_shuffle.py
"""

import torch

from pnp_utils_style import quantize
from tops_config import CFG, set_cfg


def attn(q, k, v):
    d = q.shape[-1]
    a = torch.softmax(q @ k.transpose(-1, -2) * d ** -0.5, dim=-1)
    return a @ v


def test_joint_permutation():
    torch.manual_seed(0)
    nq, nk, d = 37, 64, 32
    q = torch.randn(nq, d)
    k = torch.randn(nk, d)
    v = torch.randn(nk, d)
    out = attn(q, k, v)
    perm = torch.randperm(nk)
    err = (out - attn(q, k[perm], v[perm])).abs().max().item()
    assert err < 1e-5, f"joint permutation changed the output by {err}"
    print(f"T1 joint K-V permutation invariance      : max|diff| = {err:.3e}  PASS")

    perm2 = torch.randperm(nk)
    err2 = (out - attn(q, k[perm], v[perm2])).abs().max().item()
    assert err2 > 1e-3, f"independent permutation did not change the output ({err2})"
    print(f"T2 independent K/V permutation changes it: max|diff| = {err2:.3e}  PASS")

    qperm = torch.randperm(nq)
    err3 = (attn(q[qperm], k, v) - out[qperm]).abs().max().item()
    assert err3 < 1e-5, f"query permutation mismatch {err3}"
    print(f"T3 query permutation equivariance        : max|diff| = {err3:.3e}  PASS")


def test_quantizer_permutation():
    set_cfg(num_prototypes=8, quant_mode="kmeans", kmeans_iters=5, seed=0)
    torch.manual_seed(0)
    n, d = 64, 16
    k = torch.randn(1, n, d)
    v = torch.randn(1, n, d)
    pk, pv = quantize(k, v, CFG["num_prototypes"], mode="kmeans",
                      iters=CFG["kmeans_iters"], seed=CFG["seed"])
    perm = torch.randperm(n)
    pk2, pv2 = quantize(k[:, perm], v[:, perm], CFG["num_prototypes"], mode="kmeans",
                        iters=CFG["kmeans_iters"], seed=CFG["seed"])
    dk = torch.cdist(pk[0], pk2[0])
    dv = torch.cdist(pv[0], pv2[0])
    err = max(min(dk.min(dim=1).values.max().item(), dk.min(dim=0).values.max().item()),
              min(dv.min(dim=1).values.max().item(), dv.min(dim=0).values.max().item()))
    assert err < 1e-4, f"prototype sets differ by {err}"
    print(f"T4 prototype set permutation invariance  : max|diff| = {err:.3e}  PASS")

    pk3, _ = quantize(k, v, n + 5, mode="kmeans", iters=5, seed=0)
    assert pk3.shape[1] == n, pk3.shape
    print(f"T5 n_prototypes > n_tokens falls back    : {tuple(pk3.shape)}  PASS")


def test_prototype_capacity():
    torch.manual_seed(0)
    n, d, N = 128, 24, 8
    k = torch.randn(1, n, d)
    v = torch.randn(1, n, d)
    pk, pv = quantize(k, v, N, mode="kmeans", iters=5, seed=0)
    q = torch.randn(40, d)
    out = attn(q, pk[0], pv[0])
    r = torch.linalg.matrix_rank(out, tol=1e-5).item()
    assert r <= min(N, d), (r, N, d)
    print(f"T6 prototype-attention rank              : rank = {r} <= min(N={N}, d={d})  PASS")


if __name__ == "__main__":
    test_joint_permutation()
    test_quantizer_permutation()
    test_prototype_capacity()
    print("ALL SANITY CHECKS PASSED")
