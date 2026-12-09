"""Colab runner for the donor-background experiment (11_donor_swap) on every checkpoint in runs.zip.
Renders the test images once (all models share img_size/include_border/blur_sigma), then only runs the models."""
import os, re, subprocess, sys, time, zipfile, shutil
from pathlib import Path

os.environ["BGBIAS_DATA"] = "/content/data"
os.environ["BGBIAS_DRIVE"] = "/content/bgbias_local"      # archives cached locally, not on the (nearly full) Drive
REPO = Path("/content/dl_project")
ZIP = Path("/content/drive/MyDrive/dl/runs.zip")
RUNS = Path("/content/runs")
OUT = Path("/content/drive/MyDrive/bgbias_donor_swap")      # small result files only (~10 MB)
sys.path.insert(0, str(REPO / "src"))
t0 = time.time()
log = lambda *a: print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)

import numpy as np, pandas as pd, torch
from torchvision import transforms as T
from bgbias import donor_swap as D
from bgbias.data_setup import prepare_pets
from bgbias.models import load_checkpoint

# 1. checkpoints: only best.pt of the Pet runs
pat = re.compile(r"(?:^|/)((?:resnet|resnet50|convnext|swin|scratch)_[A-Za-z0-9]+_seed\d)/best\.pt$")
with zipfile.ZipFile(ZIP) as zf:
    members = [(m, pat.search(m.filename).group(1)) for m in zf.infolist() if pat.search(m.filename)]
    log(f"{len(members)} best.pt in runs.zip")
    for m, name in members:
        dst = RUNS / name / "best.pt"
        if dst.exists() and dst.stat().st_size == m.file_size:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(m) as src, open(dst, "wb") as f:
            shutil.copyfileobj(src, f, 1 << 24)
log("checkpoints ready:", len(list(RUNS.glob("*/best.pt"))))

# 2. data, donors, rendered images (uint8, eval transform without normalisation)
pet_root = prepare_pets()
test = pd.read_csv(REPO / "splits" / "test.csv")
manifest = D.make_donor_manifest(test, seed=0)
bg_dir = D.prepare_donor_backgrounds(pet_root, set(manifest.same_donor) | set(manifest.other_donor), "/content/donor_bg")
log("donor backgrounds ready")
geom = T.Compose([T.Resize(256), T.CenterCrop(224), T.PILToTensor()])
cache = {}
for c in D.DONOR_CONDITIONS:
    ds = D.DonorSwapDataset(manifest, pet_root, bg_dir, c, transform=geom)
    dl = torch.utils.data.DataLoader(ds, batch_size=128, num_workers=os.cpu_count() or 2)
    cache[c] = torch.cat([x for x, _ in dl])
    log(c, "rendered", tuple(cache[c].shape))
mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1) * 255
std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1) * 255

# 3. every model
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "runs").mkdir(exist_ok=True)
manifest.to_csv(OUT / "test_donor_manifest.csv", index=False)
summaries, tables = {}, {}
for run in sorted(RUNS.glob("*/best.pt")):
    name = run.parent.name
    model, cfg = load_checkpoint(run, 37, torch.device("cuda"))
    assert (cfg.get("img_size", 224), cfg.get("include_border", True), cfg.get("blur_sigma", 1.5)) == (224, True, 1.5), (name, cfg)
    base = pd.read_csv(REPO / "results" / "test" / f"{name}_predictions.csv")[["image_id", "pred_original", "pred_swapped"]]
    table = manifest.merge(base, on="image_id", validate="one_to_one")
    with torch.no_grad():
        for c, x in cache.items():
            preds = []
            for i in range(0, len(x), 256):
                xb = (x[i:i + 256].cuda().float() - mean) / std
                with torch.autocast("cuda"):
                    preds.append(model(xb).argmax(1).cpu())
            table[f"pred_{c}"] = torch.cat(preds).numpy()
    table.to_csv(OUT / "runs" / f"{name}.csv", index=False)
    tables[name], summaries[name] = table, D.donor_summary(table)
    log(name, {k: round(v * 100, 2) for k, v in summaries[name].items() if k in ("acc_original", "acc_donor_same", "acc_donor_other", "shortcut_gap", "excess_pull")})
    del model
    torch.cuda.empty_cache()

# 4. per-model summary with paired bootstrap of shortcut_gap
per_run = pd.DataFrame(summaries).T
per_run["model"] = [r.rsplit("_seed", 1)[0] for r in per_run.index]
cols = [c for c in per_run.columns if c != "model"]
res = per_run.groupby("model")[cols].mean().join(per_run.groupby("model")[cols].std().add_suffix("_std"))
boot = pd.DataFrame({m: D.bootstrap_shortcut_gap([t for r, t in tables.items() if r.rsplit("_seed", 1)[0] == m])
                     for m in res.index}).T.add_prefix("shortcut_")
res = res.join(boot)
per_run.to_csv(OUT / "donor_swap_per_run.csv")
res.to_csv(OUT / "donor_swap.csv")
show = ["acc_original", "acc_swapped", "acc_donor_same", "acc_donor_other", "gap_same", "shortcut_gap",
        "shortcut_ci_low", "shortcut_ci_high", "shortcut_p_le_0", "pull_donor", "pull_chance", "excess_pull"]
pd.set_option("display.width", 250)
print("RESULT_TABLE_BEGIN")
print((res[show] * 100).round(2).to_csv())
print("RESULT_TABLE_END")
log("done")
