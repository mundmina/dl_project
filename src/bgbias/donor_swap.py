"""Donor-background test: does the background *point to* a breed (shortcut) or only *distract*?

Every test pet is pasted onto the background of another test photo whose own pet has been erased
(OpenCV inpainting over a dilated pet mask):
  donor_same   - the donor photo shows the same breed
  donor_other  - the donor photo shows a different breed (other_label)

If a model uses background as a hint for the breed, a same-breed background helps it and an
other-breed background pulls its answer towards the donor's breed. If the background only
distracts, both donors cost about the same and the answers are not pulled towards other_label.

Metrics (donor_summary):
  shortcut_gap = acc(donor_same) - acc(donor_other)
  pull_donor   = share of donor_other predictions equal to other_label
  pull_chance  = share of swapped (Places365) predictions equal to the same other_label:
                 how often the model names that breed when the background says nothing about it
  excess_pull  = pull_donor - pull_chance
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from . import compose

DONOR_CONDITIONS = ("donor_same", "donor_other")


def make_donor_manifest(split_df, seed=0):
    """One same-breed and one other-breed donor per image (never the image itself), fixed by seed."""
    rng = np.random.default_rng(seed)
    df = split_df[["image_id", "label"]].reset_index(drop=True)
    ids, labels = df["image_id"].to_numpy(), df["label"].to_numpy()
    same, other = [], []
    for i, lab in enumerate(labels):
        same_pool = np.flatnonzero((labels == lab) & (np.arange(len(labels)) != i))
        other_pool = np.flatnonzero(labels != lab)
        same.append(rng.choice(same_pool))
        other.append(rng.choice(other_pool))
    df["same_donor"], df["other_donor"] = ids[same], ids[other]
    df["other_label"] = labels[other]
    return df


def erase_pet(img, trimap, short_side=256, dilate_frac=0.04, radius=7):
    """Background of img with its pet removed: the pet (trimap 1 and 3) plus a margin of
    dilate_frac of the short side is filled by Telea inpainting. Done at short_side pixels,
    enough for evaluation, which resizes to 256 anyway; dilation hides the pet's outline."""
    scale = short_side / min(img.size)
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    small = np.asarray(img.convert("RGB").resize(size, Image.BILINEAR))
    pet = np.asarray(Image.fromarray((trimap != 2).astype(np.uint8) * 255).resize(size, Image.NEAREST))
    k = max(3, int(round(dilate_frac * short_side)) | 1)
    mask = cv2.dilate(pet, np.ones((k, k), np.uint8))
    return Image.fromarray(cv2.inpaint(small, mask, radius, cv2.INPAINT_TELEA))


def prepare_donor_backgrounds(pet_root, image_ids, out_dir, overwrite=False):
    """Write the erased background of every donor once, as out_dir/<image_id>.jpg. Returns out_dir."""
    pet_root, out_dir = Path(pet_root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [i for i in sorted(set(image_ids)) if overwrite or not (out_dir / f"{i}.jpg").exists()]
    for n, image_id in enumerate(todo):
        img = compose.load_image(pet_root / "images" / f"{image_id}.jpg")
        trimap = compose.load_trimap(pet_root / "annotations" / "trimaps" / f"{image_id}.png")
        erase_pet(img, trimap).save(out_dir / f"{image_id}.jpg", quality=92)
        if (n + 1) % 500 == 0:
            print(f"donor backgrounds: {n + 1}/{len(todo)}")
    return out_dir


class DonorSwapDataset(Dataset):
    """Test pets on erased donor backgrounds; items are (image tensor, label) like PetBackgroundDataset."""

    def __init__(self, manifest, pet_root, bg_dir, condition, transform=None,
                 include_border=True, blur_sigma=1.5):
        assert condition in DONOR_CONDITIONS, condition
        self.df = manifest.reset_index(drop=True)
        self.pet_root, self.bg_dir = Path(pet_root), Path(bg_dir)
        self.donor_col = "same_donor" if condition == "donor_same" else "other_donor"
        self.transform = transform
        self.include_border, self.blur_sigma = include_border, blur_sigma

    def __len__(self):
        return len(self.df)

    def render(self, idx):
        image_id = self.df.at[idx, "image_id"]
        img = compose.load_image(self.pet_root / "images" / f"{image_id}.jpg")
        trimap = compose.load_trimap(self.pet_root / "annotations" / "trimaps" / f"{image_id}.png")
        alpha = compose.foreground_alpha(trimap, self.include_border, self.blur_sigma)
        bg = compose.load_image(self.bg_dir / f"{self.df.at[idx, self.donor_col]}.jpg")
        return compose.swap_background(img, alpha, bg)

    def __getitem__(self, idx):
        img = self.render(idx)
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.df.at[idx, "label"])


def donor_summary(table):
    """table: one row per test image with label, other_label, pred_original, pred_swapped,
    pred_donor_same, pred_donor_other."""
    acc = {c: float((table[f"pred_{c}"] == table["label"]).mean())
           for c in ("original", "swapped", "donor_same", "donor_other")}
    pull_donor = float((table["pred_donor_other"] == table["other_label"]).mean())
    pull_chance = float((table["pred_swapped"] == table["other_label"]).mean())
    return {**{f"acc_{c}": v for c, v in acc.items()},
            "gap_same": acc["original"] - acc["donor_same"],
            "gap_other": acc["original"] - acc["donor_other"],
            "shortcut_gap": acc["donor_same"] - acc["donor_other"],
            "pull_donor": pull_donor, "pull_chance": pull_chance, "excess_pull": pull_donor - pull_chance}


def bootstrap_shortcut_gap(tables, n_boot=2000, seed=0):
    """Paired bootstrap over images of acc(donor_same) - acc(donor_other), averaged over the given
    runs (seeds of one model). Returns mean, 95% CI and the share of resamples <= 0."""
    d = np.mean([(t["pred_donor_same"] == t["label"]).to_numpy(float)
                 - (t["pred_donor_other"] == t["label"]).to_numpy(float) for t in tables], axis=0)
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return {"mean": float(d.mean()), "ci_low": float(np.percentile(boot, 2.5)),
            "ci_high": float(np.percentile(boot, 97.5)), "p_le_0": float((boot <= 0).mean())}
