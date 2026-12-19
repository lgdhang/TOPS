"""Per-pair and set-level metrics for the TOPS revision.

Per-pair (computed for every content/style pair of a method's output directory)
  lpips          LPIPS(AlexNet) between output and content image          (content preservation, lower better)
  content_loss   VGG19 relu4_2 MSE between output and content             (lower better)
  style_loss     VGG19 relu1_1..relu5_1 Gram MSE between output and style (lower better)
  clip_content   CLIP ViT-B/32 image-image cosine, output vs content      (higher better)
  clip_style     CLIP ViT-B/32 image-text cosine, output vs "<genre> painting" (higher better)
  ssim_edge      SSIM between Sobel edge-magnitude maps, output vs content (structure, higher better)
  ssm_c          Pearson correlation of self-similarity matrices (VGG19 relu3_1, 32x32 tokens),
                 output vs content                                          (topology, higher better)
  ssc            Pearson correlation of self-similarity matrices, output vs style reference
                 (reference-specific structure copying, lower better)
  dino_copy      mean over style patches of the maximum DINOv2 cosine similarity to an output patch
                 (reference content copying, lower better)

Set-level
  fid_art        Frechet distance on art_inception 2048-d features, outputs vs style reference pool
  fid_inception  Frechet distance on torchvision InceptionV3 pool3 features
  artfid         (1 + mean LPIPS) * (1 + fid_art)
"""

import argparse
import csv
import json
import os
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import linalg
from torchvision import models, transforms

import sys

# art_inception backbone + LPIPS wrapper live in the evaluation assets
EVAL_ASSETS = os.environ.get("TOPS_EVAL_ASSETS", "/root/autodl-tmp/eval")
if EVAL_ASSETS not in sys.path:
    sys.path.insert(0, EVAL_ASSETS)

import inception  # art_inception backbone (copied from the evaluation assets)
import image_metrics

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TFM = transforms.Compose([transforms.Resize(512), transforms.ToTensor()])

# ----------------------------------------------------------------------------------
# VGG19 (identical layout to the reference evaluation code)
# ----------------------------------------------------------------------------------
class VGG(nn.Module):
    def __init__(self, pool="max"):
        super().__init__()
        self.conv1_1 = nn.Conv2d(3, 64, 3, padding=1)
        self.conv1_2 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv2_1 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv2_2 = nn.Conv2d(128, 128, 3, padding=1)
        self.conv3_1 = nn.Conv2d(128, 256, 3, padding=1)
        self.conv3_2 = nn.Conv2d(256, 256, 3, padding=1)
        self.conv3_3 = nn.Conv2d(256, 256, 3, padding=1)
        self.conv3_4 = nn.Conv2d(256, 256, 3, padding=1)
        self.conv4_1 = nn.Conv2d(256, 512, 3, padding=1)
        self.conv4_2 = nn.Conv2d(512, 512, 3, padding=1)
        self.conv4_3 = nn.Conv2d(512, 512, 3, padding=1)
        self.conv4_4 = nn.Conv2d(512, 512, 3, padding=1)
        self.conv5_1 = nn.Conv2d(512, 512, 3, padding=1)
        self.conv5_2 = nn.Conv2d(512, 512, 3, padding=1)
        self.conv5_3 = nn.Conv2d(512, 512, 3, padding=1)
        self.conv5_4 = nn.Conv2d(512, 512, 3, padding=1)
        P = nn.MaxPool2d if pool == "max" else nn.AvgPool2d
        self.pool1, self.pool2 = P(2, 2), P(2, 2)
        self.pool3, self.pool4, self.pool5 = P(2, 2), P(2, 2), P(2, 2)

    def forward(self, x, out_keys):
        out = {}
        out["r11"] = F.relu(self.conv1_1(x))
        out["r12"] = F.relu(self.conv1_2(out["r11"]))
        out["p1"] = self.pool1(out["r12"])
        out["r21"] = F.relu(self.conv2_1(out["p1"]))
        out["r22"] = F.relu(self.conv2_2(out["r21"]))
        out["p2"] = self.pool2(out["r22"])
        out["r31"] = F.relu(self.conv3_1(out["p2"]))
        out["r32"] = F.relu(self.conv3_2(out["r31"]))
        out["r33"] = F.relu(self.conv3_3(out["r32"]))
        out["r34"] = F.relu(self.conv3_4(out["r33"]))
        out["p3"] = self.pool3(out["r34"])
        out["r41"] = F.relu(self.conv4_1(out["p3"]))
        out["r42"] = F.relu(self.conv4_2(out["r41"]))
        out["r43"] = F.relu(self.conv4_3(out["r42"]))
        out["r44"] = F.relu(self.conv4_4(out["r43"]))
        out["p4"] = self.pool4(out["r44"])
        out["r51"] = F.relu(self.conv5_1(out["p4"]))
        out["r52"] = F.relu(self.conv5_2(out["r51"]))
        out["r53"] = F.relu(self.conv5_3(out["r52"]))
        out["r54"] = F.relu(self.conv5_4(out["r53"]))
        out["p5"] = self.pool5(out["r54"])
        return [out[k] for k in out_keys]


def map_vgg19_keys(sd):
    custom = ["conv1_1", "conv1_2", "conv2_1", "conv2_2", "conv3_1", "conv3_2",
              "conv3_3", "conv3_4", "conv4_1", "conv4_2", "conv4_3", "conv4_4",
              "conv5_1", "conv5_2", "conv5_3", "conv5_4"]
    official = [k for k in sd.keys() if k.startswith("features.")
                and not k.endswith("num_batches_tracked")]
    official = official[: len(custom) * 2]
    new = OrderedDict()
    for i, c in enumerate(custom):
        new[f"{c}.weight"] = sd[official[i * 2]]
        new[f"{c}.bias"] = sd[official[i * 2 + 1]]
    return new


STYLE_LAYERS = ["r11", "r21", "r31", "r41", "r51"]
CONTENT_LAYERS = ["r42"]
LOSS_LAYERS = STYLE_LAYERS + CONTENT_LAYERS

PREP_VGG = transforms.Compose([
    transforms.Resize(512), transforms.ToTensor(),
    transforms.Lambda(lambda x: x[torch.LongTensor([2, 1, 0])]),
    transforms.Normalize(mean=[0.40760392, 0.45795686, 0.48501961], std=[1, 1, 1]),
    transforms.Lambda(lambda x: x.mul_(255)),
])


def gram(inp):
    b, c, h, w = inp.size()
    fm = inp.view(b, c, h * w)
    g = torch.bmm(fm, fm.transpose(1, 2))
    g = g / (h * w)
    return g


# ----------------------------------------------------------------------------------
# structure metrics
# ----------------------------------------------------------------------------------
_SOBEL_X = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
_SOBEL_Y = _SOBEL_X.transpose(2, 3)


def edge_map(x):
    """Sobel edge magnitude of the grey-scale version of x in [0,1]."""
    g = x.mean(1, keepdim=True)
    gx = F.conv2d(g, _SOBEL_X.to(g), padding=1)
    gy = F.conv2d(g, _SOBEL_Y.to(g), padding=1)
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-12)


def _gauss(win, sigma):
    c = torch.arange(win, dtype=torch.float32) - win // 2
    g = torch.exp(-(c ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :]).view(1, 1, win, win)


def ssim(x, y, win=11, sigma=1.5):
    """Single-scale SSIM for 1-channel maps in [0,1]."""
    w = _gauss(win, sigma).to(x)
    pad = win // 2
    mu_x = F.conv2d(x, w, padding=pad)
    mu_y = F.conv2d(y, w, padding=pad)
    xx = F.conv2d(x * x, w, padding=pad)
    yy = F.conv2d(y * y, w, padding=pad)
    xy = F.conv2d(x * y, w, padding=pad)
    sx, sy, sxy = xx - mu_x ** 2, yy - mu_y ** 2, xy - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sx + sy + c2))
    return s.mean()


def self_sim(feat, size=32):
    """Cosine self-similarity matrix of pooled tokens; returns the upper triangle."""
    b, c, h, w = feat.shape
    f = F.adaptive_avg_pool2d(feat, (size, size))
    f = f.flatten(2).transpose(1, 2)          # b, n, c
    f = F.normalize(f, dim=-1)
    s = torch.bmm(f, f.transpose(1, 2))[0]
    iu = torch.triu_indices(size * size, size * size, offset=1)
    return s[iu[0], iu[1]]


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


# ----------------------------------------------------------------------------------
# backbones
# ----------------------------------------------------------------------------------
class Backbones:
    def __init__(self, art_ckpt, clip_name="openai/clip-vit-base-patch32",
                 dino_name="facebook/dinov2-base"):
        self.lpips = image_metrics.LPIPS().to(DEVICE).eval()
        official = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        self.vgg = VGG().to(DEVICE).eval()
        self.vgg.load_state_dict(map_vgg19_keys(official.state_dict()), strict=False)

        self.art = inception.Inception3().to(DEVICE)
        ck = torch.load(art_ckpt, map_location=DEVICE)
        self.art.load_state_dict(ck, strict=False)
        self.art.eval()

        self.inc = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1)
        self.inc.fc = nn.Identity()
        self.inc.to(DEVICE).eval()

        from transformers import CLIPModel, CLIPProcessor, AutoModel, AutoImageProcessor
        self.clip = CLIPModel.from_pretrained(clip_name).to(DEVICE).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(clip_name)
        self.dino = AutoModel.from_pretrained(dino_name).to(DEVICE).eval()
        self.dino_proc = AutoImageProcessor.from_pretrained(dino_name)
        self._text_cache = {}

    @torch.no_grad()
    def clip_image(self, pil):
        x = self.clip_proc(images=pil, return_tensors="pt").to(DEVICE)
        f = self.clip.get_image_features(**x)
        return F.normalize(f, dim=-1)

    @torch.no_grad()
    def clip_text(self, prompt):
        if prompt not in self._text_cache:
            x = self.clip_proc(text=[prompt], return_tensors="pt", padding=True).to(DEVICE)
            f = self.clip.get_text_features(input_ids=x["input_ids"],
                                            attention_mask=x["attention_mask"])
            self._text_cache[prompt] = F.normalize(f, dim=-1)
        return self._text_cache[prompt]

    @torch.no_grad()
    def dino_tokens(self, pil):
        x = self.dino_proc(images=pil, return_tensors="pt").to(DEVICE)
        out = self.dino(**x).last_hidden_state[:, 1:]      # drop CLS
        return F.normalize(out, dim=-1)[0]

    @torch.no_grad()
    def art_feat(self, pil):
        x = TFM(pil).unsqueeze(0).to(DEVICE)
        return self.art(x, return_features=True).cpu().numpy()

    @torch.no_grad()
    def inc_feat(self, pil):
        x = transforms.Compose([
            transforms.Resize(299), transforms.CenterCrop(299), transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])(pil).unsqueeze(0).to(DEVICE)
        return self.inc(x).cpu().numpy()


# ----------------------------------------------------------------------------------
def frechet(mu1, s1, mu2, s2, eps=1e-6):
    """Frechet distance.

    ``trace(sqrtm(s1 @ s2))`` is evaluated through the symmetric factorisation
    ``s1^{1/2} s2 s1^{1/2}`` (same spectrum as ``s1 s2``), which only needs
    eigendecompositions; those run on the GPU in float64 and take about a second
    instead of the ~25 s of ``scipy.linalg.sqrtm`` on the CPU.  The value is identical
    to the ``scipy`` reference (verified numerically).
    """
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        A = torch.as_tensor(np.asarray(s1), dtype=torch.float64, device=dev)
        B = torch.as_tensor(np.asarray(s2), dtype=torch.float64, device=dev)
        w, v = torch.linalg.eigh(A)
        w = w.clamp(min=0)
        a_sqrt = (v * w.sqrt()) @ v.T
        m = a_sqrt @ B @ a_sqrt
        m = 0.5 * (m + m.T)
        eig = torch.linalg.eigvalsh(m).clamp(min=0)
        tr_covmean = float(eig.sqrt().sum().item())
        del A, B, a_sqrt, m, eig
    except Exception:
        off = np.eye(s1.shape[0]) * eps
        covmean, _ = linalg.sqrtm((s1 + off).dot(s2 + off), disp=False)
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        tr_covmean = float(np.trace(covmean))
    diff = mu1 - mu2
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2 * tr_covmean)


def load_pil(p):
    return Image.open(p).convert("RGB")


def find_out(out_dir, pair_id):
    for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG"):
        p = os.path.join(out_dir, pair_id + ext)
        if os.path.exists(p):
            return p
    return None


def genre_of(path, genres):
    stem = os.path.splitext(os.path.basename(path))[0]
    for g in sorted(genres, key=len, reverse=True):
        if stem.startswith(g):
            return g
    return "art"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out_dir", required=True, help="directory with <pair_id>.png")
    ap.add_argument("--method", required=True)
    ap.add_argument("--art_ckpt", required=True)
    ap.add_argument("--style_pool", default="", help="dir with held-out style images for FID")
    ap.add_argument("--pool_cache", default="/root/autodl-tmp/metrics/pool_cache",
                    help="directory for cached reference-pool features")
    ap.add_argument("--exclude_pairs", default="",
                    help="pairs csv whose style images must also be removed from the pool")
    ap.add_argument("--genres", default="impressionism,post_impressionism,expressionism,"
                                        "abstract_expressionism,surrealism")
    ap.add_argument("--csv_out", default="metrics/per_pair.csv")
    ap.add_argument("--json_out", default="metrics/summary.json")
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    genres = args.genres.split(",")
    rows = list(csv.DictReader(open(args.pairs, encoding="utf-8")))
    bb = Backbones(args.art_ckpt)

    os.makedirs(os.path.dirname(args.csv_out) or ".", exist_ok=True)
    fields = ["method", "pair_id", "content", "style", "genre", "lpips", "content_loss",
              "style_loss", "clip_content", "clip_style", "ssim_edge", "ssm_c", "ssc",
              "dino_copy"]
    mode = "a" if args.append and os.path.exists(args.csv_out) else "w"
    fout = open(args.csv_out, mode, newline="", encoding="utf-8")
    writer = csv.DictWriter(fout, fieldnames=fields)
    if mode == "w":
        writer.writeheader()

    art_feats, inc_feats, lpips_vals = [], [], []
    missing = 0
    for r in rows:
        op = find_out(args.out_dir, r["pair_id"])
        if op is None:
            missing += 1
            continue
        g = load_pil(op)
        c = load_pil(r["content"])
        s = load_pil(r["style"])
        gt = TFM(c).unsqueeze(0).to(DEVICE)
        st = TFM(s).unsqueeze(0).to(DEVICE)
        ot = TFM(g).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            d_lp = float(bb.lpips(ot, gt).item())

            cf = bb.vgg(PREP_VGG(c).unsqueeze(0).to(DEVICE), LOSS_LAYERS)
            sf = bb.vgg(PREP_VGG(s).unsqueeze(0).to(DEVICE), LOSS_LAYERS)
            gf = bb.vgg(PREP_VGG(g).unsqueeze(0).to(DEVICE), LOSS_LAYERS)
            c_loss = float(F.mse_loss(gf[-1], cf[-1]).item())
            s_loss = float(np.mean([F.mse_loss(gram(gf[i]), gram(sf[i])).item()
                                    for i in range(len(STYLE_LAYERS))]))

            # structure: 32x32 token self-similarity on relu3_1 (index 2 of LOSS_LAYERS)
            ss_c = self_sim(cf[2])
            ss_o = self_sim(gf[2])
            ss_s = self_sim(sf[2])
            ssm_c = corr(ss_o, ss_c)
            ssc = corr(ss_o, ss_s)

            e_o = edge_map(ot)
            e_c = edge_map(gt)
            ssim_edge = float(ssim(e_o / (e_o.max() + 1e-8), e_c / (e_c.max() + 1e-8)).item())

            fi_c = bb.clip_image(c)
            fi_o = bb.clip_image(g)
            ft = bb.clip_text(f"a {genre_of(r['style'], genres)} painting")
            clip_content = float((fi_o * fi_c).sum().item())
            clip_style = float((fi_o * ft).sum().item())

            dt_s = bb.dino_tokens(s)
            dt_o = bb.dino_tokens(g)
            sim = dt_s @ dt_o.transpose(0, 1)
            dino_copy = float(sim.max(dim=1).values.mean().item())

            art_feats.append(bb.art_feat(g))
            inc_feats.append(bb.inc_feat(g))
        lpips_vals.append(d_lp)

        writer.writerow({
            "method": args.method, "pair_id": r["pair_id"], "content": r["content"],
            "style": r["style"], "genre": genre_of(r["style"], genres),
            "lpips": d_lp, "content_loss": c_loss, "style_loss": s_loss,
            "clip_content": clip_content, "clip_style": clip_style,
            "ssim_edge": ssim_edge, "ssm_c": ssm_c, "ssc": ssc, "dino_copy": dino_copy,
        })
        fout.flush()
    fout.close()

    art = np.concatenate(art_feats, 0)
    inc = np.concatenate(inc_feats, 0)
    out = {"method": args.method, "n_pairs": len(lpips_vals), "missing": missing}

    # style reference pools
    pools = {}
    style_paths = sorted({r["style"] for r in rows})
    pools["style_used"] = style_paths
    if args.style_pool:
        extra = sorted(os.path.join(args.style_pool, f)
                       for f in os.listdir(args.style_pool)
                       if f.lower().endswith((".jpg", ".png", ".jpeg")))
        # the held-out pool must not contain a style image that is used by the evaluated
        # pairs, nor one that is used by the validation subset (the pool is the 20 images
        # per genre that belong to neither split)
        used = {os.path.basename(p) for p in style_paths}
        if args.exclude_pairs and os.path.exists(args.exclude_pairs):
            used |= {os.path.basename(r["style"])
                     for r in csv.DictReader(open(args.exclude_pairs, encoding="utf-8"))}
        pools["style_pool"] = [p for p in extra if os.path.basename(p) not in used]

    for pname, paths in pools.items():
        if len(paths) < 2:
            continue
        cache_f = os.path.join(args.pool_cache, f"{pname}_{len(paths)}.npz") \
            if args.pool_cache else ""
        if cache_f and os.path.exists(cache_f):
            z = np.load(cache_f)
            a, i = z["art"], z["inc"]
        else:
            a = np.concatenate([bb.art_feat(load_pil(p)) for p in paths], 0)
            i = np.concatenate([bb.inc_feat(load_pil(p)) for p in paths], 0)
            if cache_f:
                os.makedirs(args.pool_cache, exist_ok=True)
                np.savez(cache_f, art=a, inc=i)
        fid_a = frechet(art.mean(0), np.cov(art, rowvar=False),
                        a.mean(0), np.cov(a, rowvar=False))
        fid_i = frechet(inc.mean(0), np.cov(inc, rowvar=False),
                        i.mean(0), np.cov(i, rowvar=False))
        out[f"fid_art_{pname}"] = fid_a
        out[f"fid_inception_{pname}"] = fid_i
        out[f"artfid_{pname}"] = (1 + float(np.mean(lpips_vals))) * (1 + fid_a)
        out[f"n_ref_{pname}"] = len(paths)

    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
