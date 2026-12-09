"""Colab runner for the three G02 feedback experiments. Run one stage at a time:

    STAGE=train    python tools/run_g02_colab.py   # EfficientNet-B0 A and B, seeds 0-2 (~1 h on a T4)
    STAGE=prereg   python tools/run_g02_colab.py   # probe of the new models -> predicted gap, written BEFORE
                                                   # any swapped accuracy exists for them; commit it, then:
    STAGE=eval     python tools/run_g02_colab.py   # EfficientNet-B0 on the four test conditions + check
    STAGE=multibg  python tools/run_g02_colab.py   # same pet on 9 backgrounds incl. paste-back, all models
    STAGE=occlusion python tools/run_g02_colab.py  # occlusion vs Grad-CAM on flipped images, ResNet models

Checkpoints of the 51 Pet runs come from MyDrive/dl/runs.zip, the EfficientNet runs are written to
MyDrive/bgbias_g02/runs. Outputs (small CSV / JSON / NPZ files) go to MyDrive/bgbias_g02.
"""
import json, os, re, shutil, sys, time, zipfile
from pathlib import Path

os.environ.setdefault("BGBIAS_DATA", "/content/data")
os.environ.setdefault("BGBIAS_DRIVE", "/content/bgbias_local")   # dataset archives cached locally, Drive is nearly full
os.environ.setdefault("BGBIAS_WORKERS", "2")
REPO = Path(os.environ.get("REPO_DIR", "/content/dl_project"))
ZIP = Path("/content/drive/MyDrive/dl/runs.zip")
RUNS = Path("/content/runs")
OUT = Path(os.environ.get("G02_OUT", "/content/drive/MyDrive/bgbias_g02"))
EFF_RUNS = OUT / "runs"
STAGE = os.environ.get("STAGE", "")
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
sys.path.insert(0, str(REPO / "src"))
t0 = time.time()
log = lambda *a: print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)

import numpy as np, pandas as pd, torch, yaml
from torchvision import transforms as T
from bgbias.project import load_project_data, make_dataset
from bgbias.models import build_model, load_checkpoint, strip_head
from bgbias.train import make_loader

OUT.mkdir(parents=True, exist_ok=True)
EFF_RUNS.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
data = load_project_data(REPO)
TEST = data.splits["test"].reset_index(drop=True)
EFF = [f"effnet_{v}_seed{s}" for v in ("A", "B") for s in SEEDS]


def extract_checkpoints(pattern=r"(?:resnet|resnet50|convnext|swin|scratch)_[A-Za-z0-9]+_seed\d"):
    pat = re.compile(rf"(?:^|/)({pattern})/best\.pt$")
    with zipfile.ZipFile(ZIP) as zf:
        for m in zf.infolist():
            hit = pat.search(m.filename)
            if not hit:
                continue
            dst = RUNS / hit.group(1) / "best.pt"
            if dst.exists() and dst.stat().st_size == m.file_size:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, open(dst, "wb") as f:
                shutil.copyfileobj(src, f, 1 << 24)
    for run in EFF:                      # EfficientNet checkpoints live on Drive, link them in
        src = EFF_RUNS / run / "best.pt"
        if src.exists():
            (RUNS / run).mkdir(parents=True, exist_ok=True)
            dst = RUNS / run / "best.pt"
            if not dst.exists():
                dst.symlink_to(src)
    runs = sorted(p.parent.name for p in RUNS.glob("*/best.pt"))
    log(len(runs), "checkpoints ready")
    return runs


def base_predictions(name):
    """Existing test predictions (original, swapped, fgonly, bgonly) of a run."""
    for p in (REPO / "results" / "test" / f"{name}_predictions.csv", OUT / "test" / f"{name}_predictions.csv"):
        if p.exists():
            return pd.read_csv(p)
    raise FileNotFoundError(name)


# ----------------------------------------------------------------------------------------------- train
if STAGE == "train":
    from bgbias.train import train, load_config
    for variant in ("A", "B"):
        cfg = load_config(REPO / "configs" / f"effnet_{variant}.yaml")
        for seed in SEEDS:
            log("training", cfg["name"], "seed", seed)
            train(cfg, seed, data, EFF_RUNS / f"{cfg['name']}_seed{seed}", device=dev)
    log("done")

# ---------------------------------------------------------------------------------------------- prereg
if STAGE == "prereg":
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from bgbias import probe_predict as P

    # identical to notebook 05b
    scenes = data.manifests["test"].set_index("image_id").loc[data.splits["test"].image_id, "bg_category"].to_numpy()
    loader = make_loader(make_dataset(data, "test", condition="swapped"), 128, False, 0, 2)

    @torch.no_grad()
    def features(model):
        model.eval()
        out = []
        for x, _ in loader:
            with torch.autocast("cuda"):
                out.append(model(x.to(dev, non_blocking=True)).float().cpu())
        return torch.cat(out).numpy()

    def probe(feats):
        clf = make_pipeline(StandardScaler(), PCA(128, random_state=0), LogisticRegression(max_iter=2000, C=0.5))
        return cross_val_score(clf, feats, scenes, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()

    rows = [{"run": "imagenet_efficientnet_b0", "model": "imagenet_efficientnet_b0",
             "scene_acc": probe(features(strip_head(build_model("efficientnet_b0", 37), "efficientnet_b0").to(dev)))}]
    log("imagenet_efficientnet_b0", rows[-1]["scene_acc"])
    for run in EFF:
        model, cfg = load_checkpoint(EFF_RUNS / run / "best.pt", 37, dev)
        assert not (EFF_RUNS / run / "history.json").exists() or "val_acc_swapped" not in \
            json.loads((EFF_RUNS / run / "history.json").read_text())[0], "run was monitored on swapped images"
        rows.append({"run": run, "model": run.rsplit("_seed", 1)[0],
                     "scene_acc": probe(features(strip_head(model, cfg["arch"])))})
        log(run, rows[-1]["scene_acc"])
    probes = pd.DataFrame(rows)
    probes.to_csv(OUT / "probing_effnet_runs.csv", index=False)
    mean = (probes.groupby("model").scene_acc.mean() * 100).to_dict()
    table = P.load_table(REPO / "results/analysis/probing.csv", REPO / "results/analysis/summary_per_run.csv")
    rec = P.preregister(mean, table, OUT / "g02_preregistered_prediction.json",
                        note="Written from the probes alone; no accuracy on swapped images had been computed for "
                             "EfficientNet-B0 (trained with monitor_swapped: false).")
    print("PREREG_BEGIN"); print(json.dumps(rec, indent=1, default=float)); print("PREREG_END")
    log("done: commit g02_preregistered_prediction.json before STAGE=eval")

# ------------------------------------------------------------------------------------------------ eval
if STAGE == "eval":
    from bgbias.evaluate import predictions_table, summarize, torch_predict_fn
    from bgbias import probe_predict as P
    rec_path = OUT / "g02_preregistered_prediction.json"
    assert rec_path.exists(), "run STAGE=prereg first"
    (OUT / "test").mkdir(exist_ok=True)
    summ = {}
    for run in EFF:
        model, cfg = load_checkpoint(EFF_RUNS / run / "best.pt", 37, dev)
        table = predictions_table(data, "test", torch_predict_fn(model, data, "test", dev,
                                                                  include_border=cfg["include_border"],
                                                                  blur_sigma=cfg["blur_sigma"], img_size=cfg["img_size"]))
        table.to_csv(OUT / "test" / f"{run}_predictions.csv", index=False)
        summ[run] = {**summarize(table), "model": run.rsplit("_seed", 1)[0]}
        log(run, {k: round(v * 100, 2) for k, v in summ[run].items() if k in ("acc_original", "acc_swapped", "gap_swap")})
    per_run = pd.DataFrame(summ).T
    per_run.to_csv(OUT / "summary_per_run_effnet.csv")
    gaps = per_run.groupby("model").gap_swap.mean().astype(float) * 100
    chk = P.check(json.loads(rec_path.read_text()), gaps.to_dict())
    chk.to_csv(OUT / "g02_prediction_check.csv", index=False)
    print("CHECK_BEGIN"); print(chk.round(3).to_csv(index=False)); print(per_run.to_csv()); print("CHECK_END")
    log("done")

# --------------------------------------------------------------------------------------------- multibg
if STAGE == "multibg":
    from bgbias import donor_swap as D, multibg as M
    runs = extract_checkpoints()
    pet_root, places_root = data.pet_root, data.places_root
    donor = D.make_donor_manifest(TEST, seed=0)
    erased = D.prepare_donor_backgrounds(pet_root, set(TEST.image_id) | set(donor.same_donor) | set(donor.other_donor),
                                         "/content/donor_bg")
    scenes = M.make_scene_manifest(TEST, data.manifests["test"], data.bg_pool("test"), seed=0)
    scenes.to_csv(OUT / "test_scene_manifest.csv", index=False)
    donor.to_csv(OUT / "test_donor_manifest.csv", index=False)
    log("backgrounds ready")
    geom = T.Compose([T.Resize(256), T.CenterCrop(224), T.PILToTensor()])
    cache = {}
    nw = os.cpu_count() or 2
    for c in M.MULTI_CONDITIONS:
        ds = M.MultiBackgroundDataset(TEST, pet_root, places_root, erased, scenes, c, transform=geom)
        cache[c] = torch.cat([x for x, _ in torch.utils.data.DataLoader(ds, batch_size=128, num_workers=nw)])
        log(c, "rendered")
    for c in D.DONOR_CONDITIONS:
        ds = D.DonorSwapDataset(donor, pet_root, erased, c, transform=geom)
        cache[c] = torch.cat([x for x, _ in torch.utils.data.DataLoader(ds, batch_size=128, num_workers=nw)])
        log(c, "rendered")
    # a few example renders for the report figure
    ex = TEST.sample(6, random_state=1).index.tolist()
    np.savez_compressed(OUT / "multibg_examples.npz", ids=TEST.image_id[ex].to_numpy(),
                        **{c: cache[c][ex].numpy() for c in cache})
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255
    (OUT / "multibg_runs").mkdir(exist_ok=True)
    summaries, tables = {}, {}
    for name in runs:
        path = OUT / "multibg_runs" / f"{name}.csv"
        if path.exists():
            table = pd.read_csv(path)
        else:
            model, cfg = load_checkpoint(RUNS / name / "best.pt", 37, dev)
            base = base_predictions(name)[["image_id", "label", "pred_original", "pred_swapped"]]
            table = TEST[["image_id", "label"]].merge(base.drop(columns="label"), on="image_id", validate="one_to_one")
            table = table.rename(columns={"pred_swapped": "pred_scene1"})
            table["other_label"] = donor["other_label"].to_numpy()
            with torch.no_grad():
                for c, x in cache.items():
                    preds = []
                    for i in range(0, len(x), 256):
                        xb = (x[i:i + 256].to(dev).float() - mean) / std
                        with torch.autocast("cuda"):
                            preds.append(model(xb).argmax(1).cpu())
                    table[f"pred_{c}"] = torch.cat(preds).numpy()
            table.to_csv(path, index=False)
            del model
            torch.cuda.empty_cache()
        tables[name], summaries[name] = table, M.summary(table)
        log(name, {k: round(v * 100, 2) for k, v in summaries[name].items()
                   if k in ("acc_original", "acc_pasteback", "acc_donor_same", "acc_scene_mean", "edit_cost", "mixed")})
    per_run = pd.DataFrame(summaries).T
    per_run["model"] = [r.rsplit("_seed", 1)[0] for r in per_run.index]
    per_run.to_csv(OUT / "multibg_per_run.csv")
    cols = [c for c in per_run.columns if c != "model"]
    res = per_run.groupby("model")[cols].mean().join(per_run.groupby("model")[cols].std().add_suffix("_std"))
    for a, b, key in (("original", "pasteback", "edit"), ("pasteback", "donor_same", "donor"),
                      ("pasteback", "scene_mean", "scene")):
        boot = pd.DataFrame({m: M.bootstrap_diff([t for r, t in tables.items() if r.rsplit("_seed", 1)[0] == m], a, b)
                             for m in res.index}).T.add_prefix(f"{key}_")
        res = res.join(boot)
    res.to_csv(OUT / "multibg.csv")
    print("MULTIBG_BEGIN"); print((res[["acc_original", "acc_pasteback", "acc_donor_same", "acc_donor_other",
                                        "acc_scene_mean", "edit_cost", "edit_ci_low", "edit_ci_high", "scene_cost",
                                        "mixed", "all5_correct", "none_correct"]] * 100).round(2).to_csv())
    print("MULTIBG_END")
    log("done")

# ------------------------------------------------------------------------------------------- occlusion
if STAGE == "occlusion":
    from bgbias.attribution import RegionViews, VIEWS
    from bgbias import occlusion as O
    runs = [r for r in extract_checkpoints(r"(?:resnet|resnet50|scratch)_[A-Za-z0-9]+_seed\d")
            if not r.startswith(("convnext", "swin", "effnet"))]
    base_ds = make_dataset(data, "test", condition="swapped")
    views = RegionViews(base_ds)
    i_orig, i_swap = VIEWS.index("original"), VIEWS.index("swapped")
    N_STABLE = int(os.environ.get("N_STABLE", "100"))
    (OUT / "occlusion_runs").mkdir(exist_ok=True)
    keep_maps = {"resnet_A_seed0", "resnet_B_seed0", "scratch_A_seed0"}
    for name in runs:
        path = OUT / "occlusion_runs" / f"{name}.csv"
        if path.exists():
            continue
        model, cfg = load_checkpoint(RUNS / name / "best.pt", 37, dev)
        layer = model.layer4
        pred = base_predictions(name).set_index("image_id").loc[TEST.image_id]
        ok_o = (pred.pred_original.to_numpy() == TEST.label.to_numpy())
        ok_s = (pred.pred_swapped.to_numpy() == TEST.label.to_numpy())
        flipped = np.flatnonzero(ok_o & ~ok_s)
        stable = np.flatnonzero(ok_o & ok_s)
        stable = np.random.default_rng(0).choice(stable, size=min(N_STABLE, len(stable)), replace=False)
        rows, maps = [], []
        for group, idx in (("flipped", flipped), ("stable", stable)):
            for i in idx:
                x6, mask, y = views[int(i)]
                mask = mask.to(dev)
                for view, j, p in (("original", i_orig, pred.pred_original.iloc[i]), ("swapped", i_swap, pred.pred_swapped.iloc[i])):
                    r, occ, cam_t, cam_p, frac = O.analyse_image(model, layer, x6[j].to(dev), mask, int(y), int(p))
                    rows.append({"image_id": TEST.image_id[i], "label": int(y), "pred": int(p), "group": group, "view": view, **r})
                    if name in keep_maps and group == "flipped" and len(maps) < 24:
                        maps.append((TEST.image_id[i], view, occ, cam_t, cam_p, frac))
        pd.DataFrame(rows).to_csv(path, index=False)
        if maps:
            np.savez_compressed(OUT / "occlusion_runs" / f"{name}_maps.npz",
                                ids=np.array([m[0] for m in maps]), views=np.array([m[1] for m in maps]),
                                occ=np.stack([m[2] for m in maps]), cam_true=np.stack([m[3] for m in maps]),
                                cam_pred=np.stack([m[4] for m in maps]), pet_frac=np.stack([m[5] for m in maps]))
        log(name, "flipped", len(flipped), "stable", len(stable))
        del model
        torch.cuda.empty_cache()
    log("done")
