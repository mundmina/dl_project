"""Occlusion versus Grad-CAM on the images whose prediction flips when the background changes (G02 feedback).

For an image x and its true breed y, the breed score is f(x) = log p(y | x) (same unit as attribution.py).
Occlusion paints a region with the neutral gray and records how much the score drops:

  region level   d_pet = f(x) - f(pet grayed)        d_bg = f(x) - f(background grayed)
  patch level    d_k   = f(x) - f(patch k grayed)    for the 7 x 7 grid of 32-pixel patches,
                 the same grid as the last ResNet block, so Grad-CAM and occlusion have one value per cell.

A positive drop means the region supported the true breed; a negative drop means it worked against it
(graying it out raised the score). Grad-CAM keeps only positive evidence (ReLU) for the class it is
computed for, so it cannot show a background that hurts the true breed. We therefore compute it for
the true breed and for the predicted (wrong) breed, at the native 7 x 7 resolution.

Per image we report
  occ_bg_share     share of positive patch drops that lies on the background
  cam_bg_share     share of Grad-CAM mass on the background (true breed / predicted breed)
  rank_corr        Spearman correlation over the 49 cells between patch drops and Grad-CAM (true breed)
  d_pet, d_bg      region drops
Pet / background per cell = mean of the trimap mask over the cell (> 0.5 counts as pet).
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

from .datasets import IMAGENET_MEAN, IMAGENET_STD
from .compose import NEUTRAL_RGB

GRID = 7


def neutral_value(device):
    m, s = torch.tensor(IMAGENET_MEAN, device=device), torch.tensor(IMAGENET_STD, device=device)
    return ((torch.tensor(NEUTRAL_RGB, device=device, dtype=torch.float32) / 255 - m) / s).view(3, 1, 1)


def logprob(model, x, y):
    with torch.no_grad(), torch.autocast(x.device.type, enabled=x.device.type == "cuda"):
        out = model(x)
    return F.log_softmax(out.float(), 1).gather(1, y[:, None])[:, 0]


def patch_occlusion(model, x, y, grid=GRID):
    """x (3, H, W) normalised, y int. Returns the 7 x 7 map of drops f(x) - f(x with patch grayed)."""
    _, h, w = x.shape
    ph, pw = h // grid, w // grid
    gray = neutral_value(x.device)
    batch = x[None].repeat(grid * grid + 1, 1, 1, 1)
    for k in range(grid * grid):
        i, j = divmod(k, grid)
        batch[k + 1, :, i * ph:(i + 1) * ph, j * pw:(j + 1) * pw] = gray
    f = logprob(model, batch, torch.full((len(batch),), int(y), device=x.device))
    return (f[0] - f[1:]).view(grid, grid).cpu().numpy(), float(f[0])


def region_occlusion(model, x, mask, y):
    """mask (H, W) in [0, 1], 1 = pet. Returns d_pet, d_bg (drops of the true-breed log-probability)."""
    gray = neutral_value(x.device)
    m = mask[None]
    pet_grayed = m * gray + (1 - m) * x
    bg_grayed = m * x + (1 - m) * gray
    f = logprob(model, torch.stack([x, pet_grayed, bg_grayed]), torch.full((3,), int(y), device=x.device))
    return float(f[0] - f[1]), float(f[0] - f[2])


def gradcam_grid(model, x, target, layer):
    """Grad-CAM at the layer's own resolution (7 x 7 for ResNets at 224 px) for class `target`."""
    store = {}
    h = layer.register_forward_hook(lambda mod, inp, out: store.__setitem__("a", out))
    try:
        with torch.enable_grad():
            xx = x[None].clone().requires_grad_(False)
            out = model(xx)
            a = store["a"]
            g, = torch.autograd.grad(out[0, int(target)], a)
    finally:
        h.remove()
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1))[0].detach().float()
    return cam.cpu().numpy()


def cell_pet_fraction(mask, grid=GRID):
    return F.adaptive_avg_pool2d(mask[None, None].float(), grid)[0, 0].cpu().numpy()


def bg_share(values, pet_frac):
    v = np.clip(values, 0, None)
    total = v.sum()
    return float((v * (1 - pet_frac)).sum() / total) if total > 0 else np.nan


def analyse_image(model, layer, x, mask, y, pred):
    """All occlusion / Grad-CAM numbers for one view of one image."""
    occ, f_full = patch_occlusion(model, x, y)
    d_pet, d_bg = region_occlusion(model, x, mask, y)
    cam_true = gradcam_grid(model, x, y, layer)
    cam_pred = gradcam_grid(model, x, pred, layer) if int(pred) != int(y) else cam_true
    frac = cell_pet_fraction(mask)
    pet_cells = frac > 0.5
    rc = stats.spearmanr(occ.ravel(), cam_true.ravel()).statistic if cam_true.std() > 0 else np.nan
    return {"f_full": f_full, "d_pet": d_pet, "d_bg": d_bg,
            "occ_bg_share": bg_share(occ, frac), "cam_true_bg_share": bg_share(cam_true, frac),
            "cam_pred_bg_share": bg_share(cam_pred, frac), "rank_corr": rc,
            "occ_bg_neg": float(np.clip(occ, None, 0)[~pet_cells].sum()),   # background cells that HURT the breed
            "pet_area": float(frac.mean())}, occ, cam_true, cam_pred, frac
