"""Attention / convolution patching for the TOPS revision.

Changes relative to the submitted implementation:
  * deterministic, order-independent k-means initialisation (farthest-point sampling
    seeded by the token with the largest norm) instead of a random permutation;
  * empty clusters keep their previous centroid instead of collapsing to the zero
    vector (the submitted code divided by a clamped count of 1e-5);
  * quantisation mode is configurable (kmeans / random / pool / none), which gives the
    same-token-budget controls requested by the reviewer;
  * prototype count, anchoring factor, injected blocks, RGSA and the inherited
    convolutional residual injection are all configurable;
  * support for a second style reference and mixture attention (style interpolation);
  * an optional diagnostic variant of the interpolation that aligns the two prototype
    sets with the Hungarian algorithm before interpolating the prototypes themselves
    (CFG["interp_match"] = "hungarian"); the default mixes the two attention outputs and
    needs no alignment;
  * the attention-map diagnostic no longer inverts or smooths the map, and it also
    writes quantitative summaries (entropy, spatial autocorrelation).
"""

import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from tops_config import CFG, attn_blocks, n_total


# --------------------------------------------------------------------------- utils
def _fps_init(k, n):
    """Deterministic and order-independent initial centroids.

    The result depends only on the *set* of tokens, never on their order, which is
    what makes the prototype operator well defined under a permutation of the style
    tokens (the sanity check reported in the paper).
    """
    b, hw, c = k.shape
    ar = torch.arange(b, device=k.device)
    first = k.norm(dim=-1).argmax(dim=-1)                 # [B]
    centers = k[ar, first].unsqueeze(1)                   # [B,1,C]
    dist = torch.cdist(k, centers).squeeze(-1)            # [B,HW]
    for _ in range(n - 1):
        idx = dist.argmax(dim=-1)                         # farthest token
        newc = k[ar, idx].unsqueeze(1)
        centers = torch.cat([centers, newc], dim=1)
        dist = torch.minimum(dist, torch.cdist(k, newc).squeeze(-1))
    return centers


def quantize(k, v, n, mode="kmeans", iters=5, seed=0):
    """Compress [B,HW,C] style features into [B,n,C] prototypes.

    mode:
      kmeans      : clustering quantisation with the deterministic farthest-point
                    initialisation (the proposed operator; order independent)
      kmeans_rand : the same clustering with a *seeded random* initialisation; used only
                    to measure the noise floor of the pipeline, i.e. how much the
                    output changes when an arbitrary internal choice is changed
      random      : n tokens sampled without replacement (token-reduction control)
      pool        : adaptive average pooling along the token axis (token-reduction control)
      none        : identity, i.e. hard injection of the raw key/value tensors
    """
    b, hw, c = k.shape
    if mode == "none" or n >= hw:
        return k, v

    if mode == "random":
        g = torch.Generator(device=k.device)
        g.manual_seed(int(seed))
        idx = torch.randperm(hw, generator=g, device=k.device)[:n]
        return k[:, idx, :], v[:, idx, :]

    if mode == "pool":
        kp = F.adaptive_avg_pool1d(k.transpose(1, 2), n).transpose(1, 2)
        vp = F.adaptive_avg_pool1d(v.transpose(1, 2), n).transpose(1, 2)
        return kp, vp

    # --- k-means ---------------------------------------------------------------
    if mode == "kmeans_rand":
        g = torch.Generator(device=k.device)
        g.manual_seed(int(seed))
        idx = torch.randperm(hw, generator=g, device=k.device)[:n]
        k_centroids = k[:, idx, :].clone()
    else:
        k_centroids = _fps_init(k, n)
    v_centroids = v.mean(dim=1, keepdim=True).repeat(1, n, 1)
    for _ in range(int(iters)):
        dists = torch.cdist(k, k_centroids)                 # [B,HW,n]
        labels = dists.argmin(dim=-1)                       # [B,HW]
        oh = F.one_hot(labels, num_classes=n).to(k.dtype).transpose(1, 2)  # [B,n,HW]
        count = oh.sum(dim=-1, keepdim=True)                # [B,n,1]
        nonempty = (count > 0).to(k.dtype)
        k_new = torch.bmm(oh, k) / count.clamp(min=1.0)
        v_new = torch.bmm(oh, v) / count.clamp(min=1.0)
        k_centroids = nonempty * k_new + (1.0 - nonempty) * k_centroids
        v_centroids = nonempty * v_new + (1.0 - nonempty) * v_centroids
    return k_centroids, v_centroids


def _hungarian_align(pk_ref, pk_other):
    """Permutation that matches the prototypes of ``pk_other`` to those of ``pk_ref``.

    The two prototype sets come from two independent clustering runs, so the index of a
    prototype carries no meaning across the two runs.  The match is computed per head on
    the cosine distance between the key centroids and returns the index array that has to
    be applied to the second set (keys and values alike) before the two sets can be
    interpolated row by row.  This is the diagnostic variant of the interpolation; the
    default variant mixes the two attention outputs and needs no matching at all.
    """
    from scipy.optimize import linear_sum_assignment

    a = F.normalize(pk_ref.float(), dim=-1)
    b = F.normalize(pk_other.float(), dim=-1)
    cost = 1.0 - torch.einsum("b i d, b j d -> b i j", a, b)     # [B,N,N]
    perm = torch.empty(cost.shape[0], cost.shape[1], dtype=torch.long,
                       device=pk_other.device)
    cost_np = cost.detach().cpu().numpy()
    for bi in range(cost_np.shape[0]):
        _, col = linear_sum_assignment(cost_np[bi])
        perm[bi] = torch.as_tensor(col, dtype=torch.long, device=pk_other.device)
    return perm


def _apply_perm(x, perm):
    """x: [B,N,D], perm: [B,N] -> x with the N axis reordered per batch element."""
    idx = perm.unsqueeze(-1).expand(-1, -1, x.shape[-1])
    return torch.gather(x, 1, idx)


def _morans_i(x2d):
    """Spatial autocorrelation of a 2-D map (row-standardised 4-neighbourhood)."""
    x = x2d - x2d.mean()
    denom = (x * x).sum()
    if denom <= 0:
        return 0.0
    num = 0.0
    wsum = 0.0
    h, w = x.shape
    for dy, dx in ((0, 1), (1, 0)):
        a = x[: h - dy, : w - dx]
        b = x[dy:, dx:]
        num += 2.0 * (a * b).sum()
        wsum += 2.0 * a.size
    return float(num / wsum / denom * (h * w / max(wsum, 1)))


def _save_heatmap(attn, tag_extra):
    """Save the query-axis diagnostics of one attention matrix.

    `attn` is [n_query, n_key], already averaged over the attention heads.

    Two panels are written for every variant:
      * ``attn``    the attention of every query token to the key with the largest
                    variance across queries (a style token for the hard injection, a
                    prototype for the prototype variant), min-max normalised to [0,1];
      * ``entropy`` the key-axis entropy of every query token divided by log(n_key),
                    which lies in [0,1] for *both* variants and is therefore the panel
                    that can be compared across variants with a common colour scale
                    (0 = the query commits to a single key, 1 = uniform attention).
    No inversion, no smoothing and no percentile clipping are applied.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nq, nk = attn.shape
    side = int(round(np.sqrt(nq)))
    a = attn.detach().float().cpu().numpy()

    # ---- panel 1: attention to the highest-variance key ------------------------
    top = int(a.var(axis=0).argmax())
    m = a[:, top].reshape(side, side)
    m = (m - m.min()) / (m.max() - m.min() + 1e-12)

    # ---- panel 2: normalised key-axis entropy ---------------------------------
    p = a / (a.sum(axis=1, keepdims=True) + 1e-12)
    ent = -(p * np.log(p + 1e-12)).sum(axis=1) / np.log(nk)
    e = ent.reshape(side, side)

    os.makedirs(CFG["heatmap_dir"], exist_ok=True)
    base = os.path.join(CFG["heatmap_dir"], f"{CFG['heatmap_tag']}_{tag_extra}")
    for name, img in (("attn", m), ("entropy", e)):
        plt.figure(figsize=(4, 4))
        plt.imshow(img, cmap="magma", vmin=0.0, vmax=1.0)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(f"{base}_{name}.png", bbox_inches="tight", pad_inches=0, dpi=200)
        plt.close()

    meta = {
        "tag": CFG["heatmap_tag"],
        "layer": tag_extra,
        "n_query": int(nq),
        "n_key": int(nk),
        "query_grid": f"{side}x{side}",
        "reduction": "mean over attention heads; panel attn = attention to the key with "
                     "the largest variance across queries; panel entropy = key-axis "
                     "entropy divided by log(n_key)",
        "normalisation": "min-max to [0,1] per panel; no inversion, no smoothing, "
                         "no percentile clipping; both panels use the same [0,1] colour scale",
        "top_key_index": top,
        "mean_key_entropy_normalised": float(ent.mean()),
        "mean_key_entropy_nats": float(-(p * np.log(p + 1e-12)).sum(axis=1).mean()),
        "morans_i_attn": _morans_i(m),
        "morans_i_entropy": _morans_i(e),
        "max": float(a.max()),
        "mean": float(a.mean()),
    }
    with open(f"{base}.json", "w") as f:
        json.dump(meta, f, indent=2)


def register_time(model, t):
    res_dict = {0: [0, 1, 2], 1: [0, 1, 2], 2: [0, 1, 2], 3: [0, 1, 2]}
    for res in res_dict:
        for block in res_dict[res]:
            conv_module = model.unet.up_blocks[res].resnets[block]
            setattr(conv_module, "t", t)
    down_res_dict = {0: [0, 1], 1: [0, 1], 2: [0, 1]}
    up_res_dict = {1: [0, 1, 2], 2: [0, 1, 2], 3: [0, 1, 2]}
    for res in up_res_dict:
        for block in up_res_dict[res]:
            module = model.unet.up_blocks[res].attentions[block].transformer_blocks[0].attn1
            setattr(module, "t", t)
    for res in down_res_dict:
        for block in down_res_dict[res]:
            module = model.unet.down_blocks[res].attentions[block].transformer_blocks[0].attn1
            setattr(module, "t", t)
    module = model.unet.mid_block.attentions[0].transformer_blocks[0].attn1
    setattr(module, "t", t)


# ------------------------------------------------------------------- self attention
def register_attention_control_efficient(model, injection_schedule):
    def sa_forward(self):
        to_out = self.to_out
        if isinstance(to_out, torch.nn.modules.container.ModuleList):
            to_out = to_out[0]

        def forward(x, encoder_hidden_states=None, attention_mask=None):
            batch_size, sequence_length, dim = x.shape
            is_cross = encoder_hidden_states is not None

            if is_cross:                      # cross attention is left untouched
                q = self.head_to_batch_dim(self.to_q(x))
                k = self.head_to_batch_dim(self.to_k(encoder_hidden_states))
                v = self.head_to_batch_dim(self.to_v(encoder_hidden_states))
                sim = torch.einsum("b i d, b j d -> b i j", q, k) * self.scale
                attn = sim.softmax(dim=-1)
                out = torch.einsum("b i j, b j d -> b i d", attn, v)
                return to_out(self.batch_to_head_dim(out))

            nt = n_total()
            sb = x.shape[0] // nt
            n_style = CFG["n_style"]

            q_all = self.to_q(x)
            k_all = self.to_k(x)
            v_all = self.to_v(x)

            q_c, k_c, v_c = q_all[0:sb], k_all[0:sb], v_all[0:sb]
            styles = []
            for j in range(n_style):
                s = (1 + j) * sb
                styles.append((q_all[s:s + sb], k_all[s:s + sb], v_all[s:s + sb]))
            iu = (1 + n_style) * sb
            q_u, v_u = q_all[iu:iu + sb], v_all[iu:iu + sb]
            q_t, v_t = q_all[iu + sb:iu + 2 * sb], v_all[iu + sb:iu + 2 * sb]

            # ---- reference streams keep their own trajectory --------------------
            q_c_h = self.head_to_batch_dim(q_c)
            k_c_h = self.head_to_batch_dim(k_c)
            v_c_h = self.head_to_batch_dim(v_c)
            sim_c = torch.einsum("b i d, b j d -> b i j", q_c_h, k_c_h) * self.scale
            attn_c = sim_c.softmax(dim=-1)
            out_content_ref = self.batch_to_head_dim(
                torch.einsum("b i j, b j d -> b i d", attn_c, v_c_h))

            out_style_refs = []
            for (q_s, k_s, v_s) in styles:
                q_s_h = self.head_to_batch_dim(q_s)
                k_s_h = self.head_to_batch_dim(k_s)
                v_s_h = self.head_to_batch_dim(v_s)
                sim_s = torch.einsum("b i d, b j d -> b i j", q_s_h, k_s_h) * self.scale
                out_style_refs.append(self.batch_to_head_dim(
                    torch.einsum("b i j, b j d -> b i d", sim_s.softmax(dim=-1), v_s_h)))

            # ---- topology-free style prototypes ---------------------------------
            protos = []
            for (q_s, k_s, v_s) in styles:
                pk, pv = quantize(
                    k_s, v_s,
                    n=CFG["num_prototypes"],
                    mode=CFG["quant_mode"],
                    iters=CFG["kmeans_iters"],
                    seed=CFG["seed"],
                )
                protos.append((self.head_to_batch_dim(pk), self.head_to_batch_dim(pv)))

            alpha = CFG["interp_alpha"] if n_style > 1 else 1.0
            beta = CFG["beta"]
            use_rgsa = CFG["use_rgsa"]

            def style_branch(q_head):
                if CFG["interp_match"] == "hungarian" and len(protos) > 1:
                    # diagnostic variant: align the two prototype sets and interpolate
                    # the prototypes themselves, then run a single prototype attention
                    (pk1, pv1), (pk2, pv2) = protos[0], protos[1]
                    perm = _hungarian_align(pk1, pk2)
                    pk2 = _apply_perm(pk2, perm)
                    pv2 = _apply_perm(pv2, perm)
                    pk = alpha * pk1 + (1.0 - alpha) * pk2
                    pv = alpha * pv1 + (1.0 - alpha) * pv2
                    sim = torch.einsum("b i d, b j d -> b i j", q_head, pk) * self.scale
                    return torch.einsum("b i j, b j d -> b i d", sim.softmax(dim=-1), pv)
                acc = None
                for j, (pk_h, pv_h) in enumerate(protos):
                    w = alpha if j == 0 else (1.0 - alpha)
                    sim = torch.einsum("b i d, b j d -> b i j", q_head, pk_h) * self.scale
                    o = torch.einsum("b i j, b j d -> b i d", sim.softmax(dim=-1), pv_h)
                    acc = w * o if acc is None else acc + w * o
                return acc

            def fuse(q_head, v_head):
                out_style = style_branch(q_head)
                if not use_rgsa:
                    return self.batch_to_head_dim(out_style)
                out_content = torch.einsum("b i j, b j d -> b i d", attn_c, v_head)
                return self.batch_to_head_dim(beta * out_content + (1.0 - beta) * out_style)

            # ---- optional diagnostic: query-axis attention map ------------------
            want = CFG["heatmap_seq_len"] in (0, sequence_length)
            if CFG["save_heatmap"] and want:
                t_val = self.t.item() if isinstance(self.t, torch.Tensor) else self.t
                if t_val <= CFG["heatmap_t_max"] and not getattr(self, "_hm_done", False):
                    q_t_h = self.head_to_batch_dim(q_t)
                    pk_h, pv_h = protos[0]
                    sim = torch.einsum("b i d, b j d -> b i j", q_t_h, pk_h) * self.scale
                    a = sim.softmax(dim=-1).mean(dim=0)          # average over heads
                    _save_heatmap(a, f"L{self._layer_id}_t{t_val}")
                    self._hm_done = True

            out_uncond = fuse(self.head_to_batch_dim(q_u), self.head_to_batch_dim(v_u))
            out_cond = fuse(self.head_to_batch_dim(q_t), self.head_to_batch_dim(v_t))

            out = torch.cat([out_content_ref] + out_style_refs + [out_uncond, out_cond], dim=0)
            return to_out(out)

        return forward

    for (up_i, blk_i) in attn_blocks():
        module = model.unet.up_blocks[up_i].attentions[blk_i].transformer_blocks[0].attn1
        module.forward = sa_forward(module)
        setattr(module, "injection_schedule", injection_schedule)
        setattr(module, "_layer_id", f"{up_i}_{blk_i}")
        setattr(module, "_hm_done", False)


# ----------------------------------------------------------- conv residual injection
def register_conv_control_efficient(model, injection_schedule):
    def conv_forward(self):
        def forward(input_tensor, temb):
            hidden_states = input_tensor

            hidden_states = self.norm1(hidden_states)
            hidden_states = self.nonlinearity(hidden_states)

            if self.upsample is not None:
                if hidden_states.shape[0] >= 64:
                    input_tensor = input_tensor.contiguous()
                    hidden_states = hidden_states.contiguous()
                input_tensor = self.upsample(input_tensor)
                hidden_states = self.upsample(hidden_states)
            elif self.downsample is not None:
                input_tensor = self.downsample(input_tensor)
                hidden_states = self.downsample(hidden_states)

            hidden_states = self.conv1(hidden_states)

            if temb is not None:
                temb = self.time_emb_proj(self.nonlinearity(temb))[:, :, None, None]

            if temb is not None and self.time_embedding_norm == "default":
                hidden_states = hidden_states + temb

            hidden_states = self.norm2(hidden_states)

            if temb is not None and self.time_embedding_norm == "scale_shift":
                scale, shift = torch.chunk(temb, 2, dim=1)
                hidden_states = hidden_states * (1 + scale) + shift

            hidden_states = self.nonlinearity(hidden_states)
            hidden_states = self.dropout(hidden_states)
            hidden_states = self.conv2(hidden_states)

            if (self.injection_schedule is not None
                    and (self.t in self.injection_schedule or self.t == 1000)):
                # content reference (index 0) is written into both target streams
                nt = n_total()
                sb = int(hidden_states.shape[0] // nt)
                hidden_states[(nt - 2) * sb:(nt - 1) * sb] = hidden_states[:sb]
                hidden_states[(nt - 1) * sb:] = hidden_states[:sb]

            if self.conv_shortcut is not None:
                input_tensor = self.conv_shortcut(input_tensor)

            return (input_tensor + hidden_states) / self.output_scale_factor

        return forward

    if not CFG["use_conv_inject"]:
        return
    res_dict = {1: [0, 1, 2], 2: [0, 1, 2]}
    for res in res_dict:
        for block in res_dict[res]:
            conv_module = model.unet.up_blocks[res].resnets[block]
            conv_module.forward = conv_forward(conv_module)
            setattr(conv_module, "injection_schedule", injection_schedule)
