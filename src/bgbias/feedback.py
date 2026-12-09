"""Experiments added after the course feedback (notebook 12_feedback).

Feedback point 1 — prospective probe test: `frozen_predictors` / `predict_gap` turn the probe score of a model that
    has never been evaluated on swapped images into a predicted gap, with the line fitted on the nine ResNet-18
    variants (tools/probe_prediction.py). Training, probing and evaluation reuse train.train, the probe of 05b and
    evaluate.predictions_table.

Feedback point 2 — the same pet on several backgrounds, with a paste-back control:
    every test pet is shown in FIXED_VIEWS plus K swapped versions (K scenes from K different test-pool categories;
    slot 0 is the fixed background of the main swapped condition).
      pasteback_exact   the soft-alpha cut-out pasted back onto the untouched photo (the compositing code alone)
      pasteback_inpaint the pet cut out, the hole in the photo filled by inpainting, the pet pasted back
                        (the seam is blended with filled-in pixels, as in a swap with a foreign scene)
      pasteback_lowres  as pasteback_inpaint, with the background at the resolution a 256-px Places365 scene has
                        after fit_background: every step of the swap except the new scene content
      fgonly            pet on neutral gray (the existing control)
      bg_inpaint        the photo with the pet removed by inpainting: a background-only view without the gray
                        silhouette of the bg-only condition
    Decomposition: original - swapped = (original - pasteback_lowres) + (pasteback_lowres - swapped)
                                      =  editing process              +  new scene content.

Feedback point 3 — occlusion vs Grad-CAM on images whose prediction flips:
    every 16x16 patch of the 224x224 input is replaced by the neutral colour, one at a time, and the change of
    log p(true breed) and log p(wrong breed) is recorded; patches are split into pet and background by the trimap.
    The occlusion map is compared with Grad-CAM (same patch grid), and both are used to order background / pet
    patches for a restoration test: mask patches in that order until the true breed comes back.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import stats
from torch.utils.data import Dataset

from . import compose
from .datasets import IMAGENET_MEAN, IMAGENET_STD
from .gradcam import eval_mask_transform

FIXED_VIEWS = ("original", "pasteback_exact", "pasteback_inpaint", "pasteback_lowres", "fgonly", "bg_inpaint")
PLACES_SIDE = 256   # Places365 val images are 256 x 256
NEUTRAL_NORM = torch.tensor([(c / 255 - m) / s for c, m, s in zip(compose.NEUTRAL_RGB, IMAGENET_MEAN, IMAGENET_STD)],
                            dtype=torch.float32)


def view_names(k):
    return list(FIXED_VIEWS) + [f"swap_{j}" for j in range(k)]


# ------------------------------------------------------------------ point 1: frozen probe predictor
def frozen_predictors(summary_csv):
    """{predictor: (intercept, slope)} for the gap, fitted on the nine ResNet-18 variants (probe_prediction.py)."""
    s = pd.read_csv(summary_csv)
    s = s[s.target == "gap_swap"].set_index("predictor")
    return {k: (float(s.at[k, "intercept"]), float(s.at[k, "slope"])) for k in ("probe", "retained")}


def predict_gap(probe, probe_before, predictors):
    """Predicted accuracy drop on swapped images from the probe score alone (no swapped accuracy needed)."""
    a, b = predictors["probe"]
    a2, b2 = predictors["retained"]
    return {"pred_gap_probe": a + b * probe, "pred_gap_retained": a2 + b2 * probe / probe_before}


# ------------------------------------------------------------------ point 2: several backgrounds + paste-back
def multi_background_manifest(split_df, pools, base_manifest, k=10, pool="test", seed=2026):
    """K backgrounds per image from K different scene categories of `pool` (never seen in training).
    Slot 0 is the image's background in the fixed swapped manifest, so slot 0 reproduces the main result."""
    cand = pools[pools["pool"] == pool]
    by_cat = {c: g["bg_path"].tolist() for c, g in cand.groupby("category")}
    cats = sorted(by_cat)
    assert k <= len(cats), f"only {len(cats)} categories in pool {pool}"
    base = base_manifest.set_index("image_id")
    rng = np.random.default_rng(seed)
    rows = []
    for image_id in split_df["image_id"]:
        p0, c0 = base.at[image_id, "bg_path"], base.at[image_id, "bg_category"]
        rows.append({"image_id": image_id, "slot": 0, "bg_path": p0, "bg_category": c0})
        others = [c for c in cats if c != c0]
        for slot, ci in enumerate(rng.choice(len(others), size=k - 1, replace=False), start=1):
            c = others[ci]
            rows.append({"image_id": image_id, "slot": slot, "bg_path": by_cat[c][rng.integers(len(by_cat[c]))],
                         "bg_category": c})
    return pd.DataFrame(rows)


def remove_pet(img, alpha, dilate_px=7, work_side=256):
    """The photo with the pet removed: the pet region (soft mask > 0.01, dilated by `dilate_px`) is filled by
    OpenCV Telea inpainting, computed at `work_side` px for speed; pixels outside the region are untouched."""
    import cv2

    rgb = np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
    hole = (alpha > 0.01).astype(np.uint8)
    if dilate_px > 0:
        hole = cv2.dilate(hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2))
    if hole.sum() == 0:
        return img.copy()
    if hole.mean() > 0.98:   # nothing left to inpaint from
        filled = np.broadcast_to(np.array(compose.NEUTRAL_RGB, np.uint8), rgb.shape)
    else:
        h, w = hole.shape
        s = min(1.0, work_side / max(h, w))
        size = (max(1, round(w * s)), max(1, round(h * s)))
        small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        small_hole = (cv2.resize(hole.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
        filled = cv2.inpaint(small, small_hole, 3, cv2.INPAINT_TELEA)
        filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR)
    return Image.fromarray(np.where(hole[..., None] > 0, filled, rgb).astype(np.uint8))


def degrade_like_places(bg, side=PLACES_SIDE):
    """Resample to the detail a 256-px Places365 scene has after fit_background (it is scaled up to cover the photo):
    down to `side` px on the long side, then back up with the same bilinear filter fit_background uses."""
    w, h = bg.size
    s = side / max(w, h)
    if s >= 1:
        return bg.copy()
    small = bg.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    return small.resize((w, h), Image.BILINEAR)


def render_views(img, alpha, backgrounds, clean=None):
    """PIL views of one pet: FIXED_VIEWS, then one swap per background (centre crop, as in the test condition)."""
    clean = remove_pet(img, alpha) if clean is None else clean
    views = {
        "original": img,
        "pasteback_exact": compose.composite(img, alpha, img),
        "pasteback_inpaint": compose.composite(img, alpha, clean),
        "pasteback_lowres": compose.composite(img, alpha, degrade_like_places(clean)),
        "fgonly": compose.foreground_only(img, alpha),
        "bg_inpaint": clean,
    }
    return [views[v] for v in FIXED_VIEWS] + [compose.swap_background(img, alpha, bg) for bg in backgrounds]


class MultiBackgroundViews(Dataset):
    """Item: (views tensor (V, 3, H, W) in view_names(K) order, pet mask (H, W) in the same geometry, label, index).
    `base` is a PetBackgroundDataset with the eval transform (make_dataset(data, "test", condition="swapped"));
    `manifest_k` comes from multi_background_manifest. Inpainted backgrounds are cached as PNG in `cache_dir`."""

    def __init__(self, base, manifest_k, indices=None, img_size=224, cache_dir=None):
        self.base = base
        m = manifest_k.sort_values(["image_id", "slot"])
        self.bgs = m.groupby("image_id")["bg_path"].apply(list).to_dict()
        self.k = int(m["slot"].max()) + 1
        self.indices = list(range(len(base))) if indices is None else list(indices)
        self.mask_tf = eval_mask_transform(img_size)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.indices)

    def _clean(self, image_id, img, alpha):
        path = self.cache_dir / f"{image_id}.png" if self.cache_dir is not None else None
        if path is not None and path.exists():
            return compose.load_image(path)
        clean = remove_pet(img, alpha)
        if path is not None:
            clean.save(path)
        return clean

    def pil_views(self, k):
        """PIL views of item k (for figures)."""
        b = self.base
        image_id = b.df.at[self.indices[k], "image_id"]
        img = compose.load_image(b.pet_root / "images" / f"{image_id}.jpg")
        alpha = b._alpha(image_id)
        bgs = [b._background(p) for p in self.bgs[image_id]]
        return render_views(img, alpha, bgs, self._clean(image_id, img, alpha)), alpha

    def __getitem__(self, k):
        views, alpha = self.pil_views(k)
        x = torch.stack([self.base.transform(v) for v in views])
        mask = torch.from_numpy(
            np.asarray(self.mask_tf(Image.fromarray((alpha * 255).astype(np.uint8))), dtype=np.float32) / 255)
        i = self.indices[k]
        return x, mask, int(self.base.df.at[i, "label"]), i


@torch.no_grad()
def multi_background_predictions(models, loader, device, n_views):
    """Every model on every view. Returns {run: {"pred": (N, V) int16, "logp_true": (N, V) float32}} and the
    dataset indices (N,). All models see the same rendered batch, so each image is rendered once."""
    out = {run: {"pred": [], "logp_true": []} for run in models}
    order = []
    for b, (x, _, y, idx) in enumerate(loader):
        n = x.shape[0]
        x = x.to(device, non_blocking=True).flatten(0, 1)
        yy = y.to(device).repeat_interleave(n_views)
        for run, model in models.items():
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                z = model(x).float()
            out[run]["pred"].append(z.argmax(1).view(n, n_views).short().cpu())
            out[run]["logp_true"].append(F.log_softmax(z, 1).gather(1, yy[:, None])[:, 0].view(n, n_views).cpu())
        order.append(idx)
        if b % 25 == 0:
            print(f"batch {b + 1}/{len(loader)}")
    res = {run: {k: torch.cat(v).numpy() for k, v in d.items()} for run, d in out.items()}
    return res, torch.cat(order).numpy()


def per_image_values(pred, logp_true, labels, k):
    """Per-image quantities of one run. pred, logp_true: (N, V) in view_names(k) order."""
    nf = len(FIXED_VIEWS)
    correct = pred == labels[:, None]
    sw_correct = correct[:, nf:]
    flips = pred[:, nf:] != pred[:, [0]]
    vals = {f"c_{v}": correct[:, j].astype(float) for j, v in enumerate(FIXED_VIEWS)}
    vals.update({
        "acc_swap": sw_correct.mean(1), "worst": sw_correct.all(1).astype(float),
        "best": sw_correct.any(1).astype(float), "flip_frac": flips.mean(1), "flip_any": flips.any(1).astype(float),
        "flip_count": flips.sum(1).astype(float),
        "n_labels": np.array([len(set(r)) for r in pred[:, [0, *range(nf, nf + k)]]], dtype=float),
        "lp_swap_var": logp_true[:, nf:].var(1), "lp_swap_mean": logp_true[:, nf:].mean(1),
    })
    vals["edit"] = vals["c_original"] - vals["c_pasteback_lowres"]
    vals["scene"] = vals["c_pasteback_lowres"] - vals["acc_swap"]
    return vals


def dispersion(flip_count, k):
    """Variance of per-pet flip counts relative to a binomial with the same mean flip probability.
    1 = flips spread evenly over pets; > 1 = some pets flip on many backgrounds, most on none."""
    q = flip_count.mean() / k
    if q <= 0 or q >= 1:
        return np.nan
    return float(flip_count.var() / (k * q * (1 - q)))


def multi_background_metrics(pred, logp_true, labels, k):
    """Summary of one run (fractions, not percent)."""
    v = per_image_values(pred, logp_true, labels, k)
    res = {f"acc_{name}": v[f"c_{name}"].mean() for name in FIXED_VIEWS}
    res.update({
        "acc_swap_mean": v["acc_swap"].mean(), "acc_swap_slot0": (pred[:, len(FIXED_VIEWS)] == labels).mean(),
        "acc_worst_of_k": v["worst"].mean(), "acc_best_of_k": v["best"].mean(),
        "flip_mean": v["flip_frac"].mean(), "flip_any": v["flip_any"].mean(), "n_labels": v["n_labels"].mean(),
        "edit_gap_exact": v["c_original"].mean() - v["c_pasteback_exact"].mean(),
        "edit_gap_inpaint": v["c_original"].mean() - v["c_pasteback_inpaint"].mean(),
        "edit_gap": v["edit"].mean(), "scene_gap": v["scene"].mean(),
        "total_gap": v["c_original"].mean() - v["acc_swap"].mean(),
        "dispersion": dispersion(v["flip_count"], k),
        "pets_never_flip": (v["flip_count"] == 0).mean(), "pets_flip_half": (v["flip_count"] >= k / 2).mean(),
    })
    fc = np.sort(v["flip_count"])[::-1]
    res["flip_share_top10"] = fc[:max(1, round(0.1 * len(fc)))].sum() / max(fc.sum(), 1)
    lp = logp_true[:, len(FIXED_VIEWS):]
    res["bg_var_share"] = float(lp.var(1).mean() / max(lp.var(), 1e-12))   # within-pet share of the variance
    return res


def category_harm(pred, labels, categories):
    """Per background scene category: accuracy lost against the original and flip rate. categories: (N, K)."""
    nf = len(FIXED_VIEWS)
    harm = (pred[:, [0]] == labels[:, None]).astype(float) - (pred[:, nf:] == labels[:, None])
    flip = (pred[:, nf:] != pred[:, [0]]).astype(float)
    df = pd.DataFrame({"category": np.asarray(categories).ravel(), "harm": harm.ravel(), "flip": flip.ravel()})
    return df.groupby("category").agg(harm=("harm", "mean"), flip=("flip", "mean"), n=("harm", "size"))


def bootstrap(values, n_boot=2000, seed=0):
    """Mean and 95% percentile CI of per-image values (images resampled with replacement)."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    bs = values[idx].mean(1)
    return float(values.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def bootstrap_dispersion(flip_counts, k, n_boot=2000, seed=0):
    """flip_counts: (N, seeds). Dispersion averaged over seeds, CI by resampling images."""
    flip_counts = np.asarray(flip_counts, dtype=float)
    est = np.nanmean([dispersion(flip_counts[:, s], k) for s in range(flip_counts.shape[1])])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(flip_counts), len(flip_counts))
        bs.append(np.nanmean([dispersion(flip_counts[idx, s], k) for s in range(flip_counts.shape[1])]))
    return float(est), float(np.nanquantile(bs, 0.025)), float(np.nanquantile(bs, 0.975))


# ------------------------------------------------------------------ point 3: occlusion vs Grad-CAM
def patch_masks(size=224, patch=16, device="cpu"):
    """(P, 1, H, W) boolean masks, one per patch of a size/patch x size/patch grid, row-major."""
    g = size // patch
    m = torch.zeros(g * g, 1, size, size, dtype=torch.bool, device=device)
    for r in range(g):
        for c in range(g):
            m[r * g + c, 0, r * patch:(r + 1) * patch, c * patch:(c + 1) * patch] = True
    return m


def pool_patches(x, patch=16):
    """(H, W) map -> (P,) mean per patch, same order as patch_masks."""
    return F.avg_pool2d(x[None, None].float(), patch).flatten()


@torch.no_grad()
def class_logprobs(model, x, classes):
    with torch.autocast(x.device.type, enabled=x.device.type == "cuda"):
        z = model(x).float()
    return F.log_softmax(z, 1)[:, classes]


@torch.no_grad()
def occlusion_map(model, x, classes, masks, fill, chunk=98):
    """log p(class | x) - log p(class | x with one patch gray), for every patch: (P, len(classes)).
    Positive = the patch supports the class (removing it lowers the class score)."""
    base = class_logprobs(model, x[None], classes)[0]
    occ = []
    for s in range(0, len(masks), chunk):
        xs = torch.where(masks[s:s + chunk], fill.view(1, 3, 1, 1), x[None])
        occ.append(class_logprobs(model, xs, classes))
    return base[None] - torch.cat(occ), base


@torch.no_grad()
def restoration_curve(model, x, order, masks, fill, y_true, y_wrong, fracs):
    """Gray out the first round(f * len(order)) patches of `order` for every f in `fracs`.
    Returns (correct per step, margin z_true - z_wrong per step)."""
    steps = []
    for f in fracs:
        k = int(round(f * len(order)))
        steps.append(masks[order[:k]].any(0) if k > 0 else torch.zeros_like(masks[0]))
    xs = torch.where(torch.stack(steps), fill.view(1, 3, 1, 1), x[None])
    with torch.autocast(x.device.type, enabled=x.device.type == "cuda"):
        z = model(xs).float()
    return (z.argmax(1) == y_true).cpu().numpy(), (z[:, y_true] - z[:, y_wrong]).cpu().numpy()


def _spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(stats.spearmanr(a, b).statistic)


def _top_overlap(a, b, k=10):
    k = min(k, len(a))
    return len(set(np.argsort(-a)[:k]) & set(np.argsort(-b)[:k])) / k


FRACS = np.linspace(0, 1, 21)


def explain_flip(model, cam, x_orig, x_swap, mask, y, masks, fill, patch=16, n_random=3, seed=0):
    """Occlusion and Grad-CAM on one image whose prediction flips on the swapped background.
    x_orig, x_swap: (3, H, W) normalised tensors on the model's device; mask: (H, W) pet mask in [0, 1].
    Returns (record dict, restoration curves {region_ordering: (len(FRACS),) correct}), or None if the model
    does not actually flip this image to a wrong breed."""
    dev = x_swap.device
    w = int(class_logprobs(model, x_swap[None], slice(None))[0].argmax())
    y_orig = int(class_logprobs(model, x_orig[None], slice(None))[0].argmax())
    if w == y or y_orig != y:
        return None
    frac = pool_patches(mask, patch)
    is_pet = (frac >= 0.5).cpu().numpy()
    occ, base = occlusion_map(model, x_swap, [y, w], masks, fill)
    occ_true, occ_wrong = occ[:, 0].cpu().numpy(), occ[:, 1].cpu().numpy()
    cam_w = cam(x_swap[None], torch.tensor([w], device=dev))[0][0]
    cam_y = cam(x_swap[None], torch.tensor([y], device=dev))[0][0]
    camp_w = pool_patches(cam_w, patch).cpu().numpy()
    camp_y = pool_patches(cam_y, patch).cpu().numpy()
    bg = ~is_pet
    pos_w = np.clip(occ_wrong, 0, None)
    neg_y = np.clip(-occ_true, 0, None)
    gain = occ_wrong - occ_true   # how much masking the patch moves log p(true) - log p(wrong) towards the truth

    def share(v, region):
        return float(v[region].sum() / max(v.sum(), 1e-12))

    rec = {
        "pred_swapped": w, "bg_area": float(bg.mean()),
        "pixel_cam_bg_share": float((cam_w * (1 - mask)).sum() / cam_w.sum().clamp_min(1e-8)),
        "cam_bg_share": share(camp_w, bg), "occ_bg_share": share(pos_w, bg),
        "occ_true_against_bg_share": share(neg_y, bg),
        "rho_all": _spearman(camp_w, occ_wrong), "rho_bg": _spearman(camp_w[bg], occ_wrong[bg]),
        "rho_pet": _spearman(camp_w[is_pet], occ_wrong[is_pet]),
        "rho_true_all": _spearman(camp_y, occ_true), "top10_overlap": _top_overlap(camp_w, occ_wrong),
        "best_bg_gain": float(gain[bg].max()) if bg.any() else np.nan,
        "best_pet_gain": float(gain[is_pet].max()) if is_pet.any() else np.nan,
        "logp_true": float(base[0]), "logp_wrong": float(base[1]),
    }
    # whole regions at pixel precision: background gray (= fg-only) and pet gray
    m = mask[None]
    f3 = fill.view(3, 1, 1)
    full = class_logprobs(model, torch.stack([x_swap, m * x_swap + (1 - m) * f3, (1 - m) * x_swap + m * f3]),
                          slice(None))
    lp = full[:, [y, w]]
    rec.update({"d_true_mask_bg": float(lp[1, 0] - lp[0, 0]), "d_wrong_mask_bg": float(lp[1, 1] - lp[0, 1]),
                "d_true_mask_pet": float(lp[2, 0] - lp[0, 0]), "d_wrong_mask_pet": float(lp[2, 1] - lp[0, 1]),
                "restored_mask_bg": float(int(full[1].argmax()) == y),
                "restored_mask_pet": float(int(full[2].argmax()) == y)})
    # restoration: mask patches of one region in a given order until the true breed returns
    rng = np.random.default_rng(seed)
    curves = {}
    for region, sel in (("bg", bg), ("pet", is_pet)):
        ids = np.flatnonzero(sel)
        if len(ids) == 0:
            continue
        orders = {"occ": ids[np.argsort(-gain[ids], kind="stable")],
                  "cam": ids[np.argsort(-camp_w[ids], kind="stable")],
                  "camcontrast": ids[np.argsort(-(camp_w - camp_y)[ids], kind="stable")]}
        for name, order in orders.items():
            c, _ = restoration_curve(model, x_swap, torch.as_tensor(order, device=dev), masks, fill, y, w, FRACS)
            curves[f"{region}_{name}"] = c.astype(float)
        rand = [restoration_curve(model, x_swap, torch.as_tensor(rng.permutation(ids), device=dev), masks, fill, y, w,
                                  FRACS)[0].astype(float) for _ in range(n_random)]
        curves[f"{region}_random"] = np.mean(rand, 0)
        for name in ("occ", "cam", "camcontrast", "random"):
            rec[f"auc_{region}_{name}"] = float(curves[f"{region}_{name}"].mean())
        # one patch: the single patch with the largest gain; does masking it alone restore the true breed?
        single = restoration_curve(model, x_swap, torch.as_tensor(orders["occ"][:1], device=dev), masks, fill, y, w,
                                   [1.0])[0]
        rec[f"restored_one_{region}_patch"] = float(single[0])
    # the same image before the swap: where is the evidence for the (correct) breed?
    occ_o, _ = occlusion_map(model, x_orig, [y], masks, fill)
    cam_o = pool_patches(cam(x_orig[None], torch.tensor([y], device=dev))[0][0], patch).cpu().numpy()
    occ_o = np.clip(occ_o[:, 0].cpu().numpy(), 0, None)
    rec.update({"orig_occ_bg_share": share(occ_o, bg), "orig_cam_bg_share": share(cam_o, bg)})
    return rec, curves


def occlusion_maps_for_figure(model, cam, x_swap, y, w, masks, fill, patch=16):
    """Grad-CAM (wrong class) and the occlusion map of log p(true) - log p(wrong) gain as (g, g) arrays."""
    occ, _ = occlusion_map(model, x_swap, [y, w], masks, fill)
    g = int(np.sqrt(len(masks)))
    gain = (occ[:, 1] - occ[:, 0]).cpu().numpy().reshape(g, g)
    cam_w = cam(x_swap[None], torch.tensor([w], device=x_swap.device))[0][0].cpu().numpy()
    return cam_w, gain
