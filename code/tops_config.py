"""Runtime configuration shared by the TOPS revision experiments.

Every knob that the revision needs to sweep (prototype count, quantisation mode,
anchoring factor, injected blocks, number of style references, diagnostics) lives
here so that a single CLI call can produce one reproducible run.
"""

# ----------------------------------------------------------------------------- knobs
CFG = {
    # --- topology-free prototyping -------------------------------------------
    "num_prototypes": 32,      # N
    "quant_mode": "kmeans",    # kmeans | random | pool | none (= hard injection)
    "kmeans_iters": 5,
    "seed": 0,
    # --- dual track ----------------------------------------------------------
    "beta": 0.6,               # anchoring factor
    "use_rgsa": True,          # False -> pure prototype / hard injection branch
    "use_conv_inject": True,   # inherited DiffuseST convolutional residual injection
    # --- injected decoder self-attention blocks ------------------------------
    # (up_block_index, block_index); None -> the paper default, i.e. zero-based
    # decoder attention indices 4..11.
    "attn_blocks": None,
    # --- style interpolation -------------------------------------------------
    "n_style": 1,              # 2 -> mixture attention between two references
    "interp_alpha": 1.0,       # weight of the first style reference
    # "none"      -> mix the two attention outputs (default, needs no matching)
    # "hungarian" -> diagnostic: align the two prototype sets with the Hungarian
    #                algorithm on the key centroids and interpolate the prototypes
    "interp_match": "none",
    # --- diagnostics ---------------------------------------------------------
    "save_heatmap": False,
    "heatmap_dir": "heatmaps",
    "heatmap_tag": "run",
    "heatmap_t_max": 480,     # step 25 of the 50-step schedule (t = 480)
    "heatmap_seq_len": 0,     # 0 -> every injected layer; otherwise one sequence length
}

# Default injection blocks: up_blocks[1] blocks 1,2 and up_blocks[2..3] blocks 0,1,2.
# This follows the block numbering of DiffuseST: the decoder is numbered 0..11 in forward
# order over its four up-sampling stages with three blocks each, i.e.
# up_blocks[0] -> 0,1,2, up_blocks[1] -> 3,4,5, up_blocks[2] -> 6,7,8, up_blocks[3] -> 9,10,11.
# up_blocks[0] is a plain UpBlock2D and has no attention module, so the injected attention
# modules are exactly those of decoder blocks 4..11.
DEFAULT_ATTN_BLOCKS = [(1, 1), (1, 2), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2)]

# Layer groups used by the layer-range ablation.  The three stage groups inject into the
# whole up-sampling stage, which is the interpretable control (lowest / middle / highest
# resolution); the two half groups are kept for the decoder-block numbering above.
LAYER_GROUPS = {
    "low": [(1, 0), (1, 1), (1, 2)],          # up_blocks[1], 16x16 latent grid
    "mid": [(2, 0), (2, 1), (2, 2)],          # up_blocks[2], 32x32 latent grid
    "high": [(3, 0), (3, 1), (3, 2)],         # up_blocks[3], 64x64 latent grid
    "4-7": [(1, 1), (1, 2), (2, 0), (2, 1)],
    "8-11": [(2, 2), (3, 0), (3, 1), (3, 2)],
    "4-11": list(DEFAULT_ATTN_BLOCKS),
}


def attn_blocks():
    b = CFG["attn_blocks"]
    if b is None:
        return list(DEFAULT_ATTN_BLOCKS)
    return [tuple(x) for x in b]


def n_total():
    """Batch layout: [content, style_1..style_n, target_uncond, target_cond]."""
    return int(CFG["n_style"]) + 3


def set_cfg(**kw):
    for k, v in kw.items():
        if k not in CFG:
            raise KeyError(f"unknown config key: {k}")
        CFG[k] = v
    return CFG


def as_dict():
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in CFG.items()}
