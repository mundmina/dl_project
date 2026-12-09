"""The same pet on several backgrounds, with a paste-back control for the editing itself (G02 feedback).

Every test pet is shown as:
  original     - the unedited photo
  pasteback    - the pet cut out with its soft trimap mask and pasted back onto its OWN photo, whose pet
                 was first erased (the same OpenCV inpainting as the donor backgrounds). The scene is the
                 pet's own; only the editing differs from the original: mask edge, inpainted region,
                 resampling of the background. original - pasteback is the cost of the editing alone.
  donor_same   - another photo of the same breed, pet erased (bgbias.donor_swap)
  donor_other  - another photo of a different breed, pet erased
  scene1..5    - five Places365 scenes from the test pool; scene1 is the fixed `swapped` test condition,
                 scene2..5 are drawn here, never the same file twice for one pet.

All edited versions go through the same compositing (compose.swap_background, same mask, same blur),
so differences between them are differences of background content. Pasting the cut-out pet onto the
unchanged photo would return the photo itself (the pet covers its own pixels), so the control has to
erase the pet first; that is the editing step the swaps share.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from . import compose

N_SCENES = 5
SCENES = tuple(f"scene{k}" for k in range(1, N_SCENES + 1))
MULTI_CONDITIONS = ("pasteback",) + SCENES[1:]   # scene1 = existing `swapped` predictions


def make_scene_manifest(split_df, test_manifest, pool_paths, seed=0):
    """scene1 = the fixed swapped background; scene2..5 = four more distinct scenes per image."""
    rng = np.random.default_rng(seed)
    first = dict(zip(test_manifest["image_id"], test_manifest["bg_path"]))
    pool = np.asarray(pool_paths)
    rows = []
    for image_id in split_df["image_id"]:
        chosen = [first[image_id]]
        while len(chosen) < N_SCENES:
            p = pool[rng.integers(len(pool))]
            if p not in chosen:
                chosen.append(p)
        rows.append([image_id, *chosen])
    return pd.DataFrame(rows, columns=["image_id", *SCENES])


class MultiBackgroundDataset(Dataset):
    """Items are (image, label). condition: pasteback or scene2..scene5."""

    def __init__(self, split_df, pet_root, places_root, erased_dir, scene_manifest, condition,
                 transform=None, include_border=True, blur_sigma=1.5):
        assert condition in MULTI_CONDITIONS, condition
        self.df = split_df.reset_index(drop=True)
        self.pet_root, self.places_root, self.erased_dir = Path(pet_root), Path(places_root), Path(erased_dir)
        self.scene = dict(zip(scene_manifest["image_id"], scene_manifest[condition])) if condition != "pasteback" else None
        self.condition, self.transform = condition, transform
        self.include_border, self.blur_sigma = include_border, blur_sigma

    def __len__(self):
        return len(self.df)

    def render(self, idx):
        image_id = self.df.at[idx, "image_id"]
        img = compose.load_image(self.pet_root / "images" / f"{image_id}.jpg")
        trimap = compose.load_trimap(self.pet_root / "annotations" / "trimaps" / f"{image_id}.png")
        alpha = compose.foreground_alpha(trimap, self.include_border, self.blur_sigma)
        if self.condition == "pasteback":
            bg = compose.load_image(self.erased_dir / f"{image_id}.jpg")
        else:
            bg = compose.load_image(self.places_root / self.scene[image_id])
        return compose.swap_background(img, alpha, bg)

    def __getitem__(self, idx):
        img = self.render(idx)
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.df.at[idx, "label"])


ALL_CONDITIONS = ("original", "pasteback", "donor_same", "donor_other") + SCENES


def summary(table):
    """table: one row per image with label and pred_<c> for every c in ALL_CONDITIONS (accuracy in [0, 1])."""
    acc = {c: float((table[f"pred_{c}"] == table["label"]).mean()) for c in ALL_CONDITIONS}
    correct = np.stack([(table[f"pred_{s}"] == table["label"]).to_numpy() for s in SCENES], 1)
    k = correct.sum(1)
    preds = np.stack([table[f"pred_{s}"].to_numpy() for s in SCENES], 1)
    n_distinct = np.array([len(set(r)) for r in preds])
    scene_mean = float(correct.mean())
    out = {**{f"acc_{c}": v for c, v in acc.items()},
           "acc_scene_mean": scene_mean,
           "edit_cost": acc["original"] - acc["pasteback"],            # editing alone
           "donor_cost": acc["pasteback"] - acc["donor_same"],         # a new real background, same breed
           "scene_cost": acc["pasteback"] - scene_mean,                # an unrelated Places365 scene
           "flip_pasteback": float((table["pred_original"] != table["pred_pasteback"]).mean()),
           # per pet, across the five scenes
           "all5_correct": float((k == N_SCENES).mean()), "none_correct": float((k == 0).mean()),
           "mixed": float(((k > 0) & (k < N_SCENES)).mean()),
           "mean_distinct_preds": float(n_distinct.mean()),
           "scene_acc_sd": float(correct.mean(0).std(ddof=1))}         # spread between the 5 scene draws
    # pets correct on their own (pasted-back) background: how many survive every scene
    ok = (table["pred_pasteback"] == table["label"]).to_numpy()
    out["mixed_given_pasteback_ok"] = float(((k > 0) & (k < N_SCENES))[ok].mean())
    out["lost_all_given_pasteback_ok"] = float((k == 0)[ok].mean())
    return out


def bootstrap_diff(tables, cond_a, cond_b, n_boot=2000, seed=0):
    """Paired bootstrap over images of acc(cond_a) - acc(cond_b), averaged over the given runs.
    A condition name 'scene_mean' means the mean over the five scenes."""
    def correct(t, c):
        if c == "scene_mean":
            return np.mean([(t[f"pred_{s}"] == t["label"]).to_numpy(float) for s in SCENES], 0)
        return (t[f"pred_{c}"] == t["label"]).to_numpy(float)
    d = np.mean([correct(t, cond_a) - correct(t, cond_b) for t in tables], 0)
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return {"mean": float(d.mean()), "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5))}
