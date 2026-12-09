"""Tables and figures for the three G02 follow-up experiments, from the small result files that
tools/run_g02_colab.py writes (copied into results/g02/). Run from the repo root:

    python tools/make_g02_report.py

Writes results/g02/*.csv summaries, report/tables/g02_*.tex and report/figures/fig17-19.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from bgbias import probe_predict as P  # noqa: E402

G = REPO / "results" / "g02"
FIG = REPO / "report" / "figures"
TAB = REPO / "report" / "tables"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "legend.frameon": False})
BLUE, ORANGE, GREY, RED, GREEN = "#2a6fb0", "#e07b28", "#8a8a85", "#c0392b", "#2e7d32"
NICE = {"resnet_A": "R18 A", "resnet_B": "R18 B", "resnet_blur": "R18 blur", "resnet_cutmix": "R18 CutMix",
        "resnet_gray": "R18 gray", "resnet_p025": "R18 p=.25", "resnet_p100": "R18 p=1", "resnet_rrr1": "R18 RRR1",
        "resnet_rrr10": "R18 RRR10", "resnet50_A": "R50 A", "resnet50_B": "R50 B", "convnext_A": "ConvNeXt A",
        "convnext_B": "ConvNeXt B", "swin_A": "Swin A", "swin_B": "Swin B", "scratch_A": "Scratch A",
        "scratch_B": "Scratch B", "effnet_A": "EffNet A", "effnet_B": "EffNet B"}


def pp(x, d=2):
    return f"{x:.{d}f}"


# ------------------------------------------------------------------ 1. probe -> gap prediction
def probe_part():
    table = P.load_table(REPO / "results/analysis/probing.csv", REPO / "results/analysis/summary_per_run.csv")
    rules = P.fit_rules(table)
    lo = P.leave_out_raw(table)
    lf = P.leave_family_out_norm(table)
    rec = json.loads((G / "g02_preregistered_prediction.json").read_text())
    eff = pd.read_csv(G / "summary_per_run_effnet.csv", index_col=0)
    eff_gap = eff.groupby("model").gap_swap.agg(["mean", "std"]) * 100
    chk = P.check(rec, eff_gap["mean"].to_dict())
    chk.to_csv(G / "prediction_check.csv", index=False)

    scores = {"raw, 8 held-out configs": P.ranking_scores(lo.pred, lo.gap),
              "norm, leave-family-out (17)": P.ranking_scores(lf.pred, lf.gap)}
    # everything together for the held-out architecture: rank of EffNet A among all models by measured gap
    allgap = pd.concat([table.gap, eff_gap["mean"]])
    out = {"scores": scores, "rules": {k: r.describe() for k, r in rules.items()},
           "effnet_measured": eff_gap.to_dict(), "check": chk.to_dict("records"),
           "effnet_A_rank_by_gap": int((allgap > allgap["effnet_A"]).sum()) + 1, "n_models": len(allgap)}
    (G / "probe_summary.json").write_text(json.dumps(out, indent=1, default=float))

    # figure 17
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for ax, key, xcol, xlab in ((axes[0], "raw", "probe", "Scene probe accuracy (%)"),
                                (axes[1], "norm", "probe_norm", "Probe after / before fine-tuning")):
        rule = rules[key]
        xs = np.linspace(0, max(table[xcol].max(), max(e[xcol] for e in rec["predictions"].values())) * 1.08, 100)
        y, l, h = rule.predict(xs)
        ax.fill_between(xs, l, h, color=GREY, alpha=0.15, lw=0)
        ax.plot(xs, y, color=GREY, lw=1)
        fit_on = set(rule.fitted_on)
        for m, r in table.iterrows():
            inside = m in fit_on
            ax.plot(r[xcol], r.gap, "o", ms=4.5, mfc=(BLUE if inside else "white"), mec=BLUE, mew=1)
        for m, e in rec["predictions"].items():
            g = eff_gap.at[m, "mean"]
            ax.plot(e[xcol], g, "D", ms=6, color=ORANGE)
            ax.errorbar(e[xcol] + 0.0, e[f"pred_{key}"], yerr=[[e[f"pred_{key}"] - e[f"lo90_{key}"]], [e[f"hi90_{key}"] - e[f"pred_{key}"]]],
                        fmt="_", color=ORANGE, ms=10, capsize=0, lw=1, alpha=0.7)
            ax.annotate(NICE[m], (e[xcol], g), xytext=((5, 3) if m.endswith("A") else (-44, -12)), textcoords="offset points", fontsize=7, color=ORANGE)
        for m in ("scratch_A", "resnet_cutmix", "resnet50_A"):
            ax.annotate(NICE[m], (table.at[m, xcol], table.at[m, "gap"]), xytext=(4, -9), textcoords="offset points",
                        fontsize=7, color=BLUE)
        ax.axhline(0, color="#d5d4ce", lw=0.8, zorder=0)
        ax.set_xlabel(xlab)
        ax.set_ylabel("Robustness gap (pp)")
    axes[0].set_title("a  Rule fitted on 9 ResNet-18 variants (filled)", loc="left")
    axes[1].set_title("b  Normalised probe, fitted on 17 configs", loc="left")
    handles = [plt.Line2D([], [], marker="o", ls="", mfc=BLUE, mec=BLUE, label="used to fit"),
               plt.Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, label="not used to fit"),
               plt.Line2D([], [], marker="D", ls="", color=ORANGE, label="EfficientNet-B0 measured"),
               plt.Line2D([], [], marker="_", ls="", color=ORANGE, ms=10, label="its prediction, 90% PI")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "fig17_probe_prediction.png")
    plt.close(fig)
    return out, lo, lf, chk, eff_gap, rec


# ------------------------------------------------------------------ 2. multi-background + paste-back
def multibg_part():
    res = pd.read_csv(G / "multibg.csv", index_col=0)
    order = ["resnet_A", "resnet_B", "scratch_A", "scratch_B", "resnet50_A", "resnet50_B", "convnext_A", "convnext_B",
             "swin_A", "swin_B", "effnet_A", "effnet_B"]
    order = [m for m in order if m in res.index]
    # figure 18: accuracy ladder for A models, and edit cost vs scene cost for all
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
    conds = [("acc_original", "original"), ("acc_pasteback", "paste-back\n(own bg)"), ("acc_donor_same", "same-breed\nphoto"),
             ("acc_donor_other", "other-breed\nphoto"), ("acc_scene_mean", "Places365\n(5 scenes)")]
    ax = axes[0]
    for m, c, mk in (("resnet_A", BLUE, "o"), ("resnet_B", ORANGE, "o"), ("scratch_A", BLUE, "s"), ("scratch_B", ORANGE, "s")):
        if m not in res.index:
            continue
        ys = [res.at[m, k] * 100 for k, _ in conds]
        ax.plot(range(len(conds)), ys, marker=mk, color=c, lw=1, ms=4, label=NICE[m],
                ls="-" if m.startswith("resnet") else "--")
    ax.set_xticks(range(len(conds)), [l for _, l in conds], fontsize=7)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("a  Same pet, different backgrounds", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.66), ncol=2)
    ax = axes[1]
    y = np.arange(len(order))
    ax.errorbar(res.loc[order, "edit_mean"] * 100, y - 0.15,
                xerr=[(res.loc[order, "edit_mean"] - res.loc[order, "edit_ci_low"]) * 100,
                      (res.loc[order, "edit_ci_high"] - res.loc[order, "edit_mean"]) * 100],
                fmt="o", ms=4, color=GREY, label="editing alone (original − paste-back)", capsize=0, lw=1)
    ax.errorbar(res.loc[order, "scene_mean"] * 100, y + 0.15,
                xerr=[(res.loc[order, "scene_mean"] - res.loc[order, "scene_ci_low"]) * 100,
                      (res.loc[order, "scene_ci_high"] - res.loc[order, "scene_mean"]) * 100],
                fmt="s", ms=4, color=RED, label="new scene (paste-back − Places365)", capsize=0, lw=1)
    ax.axvline(0, color="#d5d4ce", lw=0.8)
    ax.set_yticks(y, [NICE[m] for m in order])
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy drop (pp), 95% CI")
    ax.set_title("b  Editing cost vs background cost", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.3), ncol=1)
    fig.tight_layout()
    fig.savefig(FIG / "fig18_multibg.png")
    plt.close(fig)

    # example renders
    ex = np.load(G / "multibg_examples.npz", allow_pickle=True)
    show = ["pasteback", "donor_same", "donor_other", "scene2", "scene3"]
    n = min(4, len(ex["ids"]))
    fig, axes = plt.subplots(n, len(show), figsize=(1.35 * len(show), 1.35 * n))
    for i in range(n):
        for j, c in enumerate(show):
            axes[i, j].imshow(ex[c][i].transpose(1, 2, 0))
            axes[i, j].set_xticks([]), axes[i, j].set_yticks([])
            for s in axes[i, j].spines.values():
                s.set_visible(False)
            if i == 0:
                axes[i, j].set_title({"pasteback": "paste-back", "donor_same": "same breed", "donor_other": "other breed",
                                      "scene2": "scene 2", "scene3": "scene 3"}[c], fontsize=8)
    fig.tight_layout(pad=0.2)
    fig.savefig(FIG / "fig18b_multibg_examples.png")
    plt.close(fig)
    return res.loc[order]


# ------------------------------------------------------------------ 3. occlusion vs Grad-CAM
def occlusion_part():
    rows = []
    for f in sorted((G / "occlusion_runs").glob("*.csv")):
        d = pd.read_csv(f)
        d["run"] = f.stem
        d["model"] = f.stem.rsplit("_seed", 1)[0]
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    d.to_csv(G / "occlusion_all.csv.gz", index=False)

    def summ(g):
        return pd.Series({
            "n": len(g),
            "d_pet": g.d_pet.median(), "d_bg": g.d_bg.median(),
            "share_bg_hurts": (g.d_bg < 0).mean(),
            "occ_bg_share": g.occ_bg_share.median(),
            "cam_true_bg_share": g.cam_true_bg_share.median(), "cam_pred_bg_share": g.cam_pred_bg_share.median(),
            "rank_corr": g.rank_corr.median(),
            "pet_area": g.pet_area.median(),
            # does Grad-CAM agree with occlusion about where the decision comes from?
            "agree_bg_major": ((g.occ_bg_share > 0.5) == (g.cam_true_bg_share > 0.5)).mean(),
            "spearman_bgshare": stats.spearmanr(g.occ_bg_share, g.cam_true_bg_share, nan_policy="omit").statistic,
        })
    by = d.groupby(["model", "group", "view"]).apply(summ, include_groups=False).reset_index()
    by.to_csv(G / "occlusion_summary.csv", index=False)
    pooled = d.groupby(["group", "view"]).apply(summ, include_groups=False).reset_index()
    pooled.to_csv(G / "occlusion_pooled.csv", index=False)

    # figure 19: (a) region drops on swapped flipped vs stable, resnet_A; (b) Grad-CAM vs occlusion background share;
    # (c) example maps
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.85, wspace=0.75)
    ax = fig.add_subplot(gs[0, :2])
    sub = d[(d.model == "resnet_A")]
    cats = [("flipped", "original"), ("flipped", "swapped"), ("stable", "original"), ("stable", "swapped")]
    pos = np.arange(len(cats))
    for k, (col, c, off) in enumerate((("d_pet", BLUE, -0.17), ("d_bg", RED, 0.17))):
        data = [sub[(sub.group == g) & (sub.view == v)][col].clip(-6, 12).to_numpy() for g, v in cats]
        bp = ax.boxplot(data, positions=pos + off, widths=0.3, showfliers=False, patch_artist=True,
                        medianprops={"color": "black", "lw": 1})
        for b in bp["boxes"]:
            b.set_facecolor(c), b.set_alpha(0.55), b.set_edgecolor(c)
    ax.axhline(0, color="#d5d4ce", lw=0.8)
    ax.set_xticks(pos, [f"{g}\n{v}" for g, v in cats], fontsize=7)
    ax.set_ylabel("Drop in log p(true breed)")
    ax.set_ylim(-3.5, 11)
    ax.set_title("a  Region occlusion, ResNet-18 A", loc="left")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=BLUE, alpha=0.55), plt.Rectangle((0, 0), 1, 1, fc=RED, alpha=0.55)],
              labels=["pet grayed", "background grayed"], loc="upper left", fontsize=7, ncol=2)
    ax = fig.add_subplot(gs[0, 2:])
    s = d[(d.group == "flipped") & (d.view == "swapped") & d.model.str.startswith("resnet_A")]
    ax.scatter(s.occ_bg_share, s.cam_true_bg_share, s=6, color=BLUE, alpha=0.5, lw=0)
    ax.plot([0, 1], [0, 1], color="#d5d4ce", lw=0.8)
    ax.set_xlabel("Background share of occlusion support")
    ax.set_ylabel("Background share of Grad-CAM")
    ax.set_title("b  Flipped, swapped images (R18 A)", loc="left")
    ax.set_xlim(-0.02, 1.02), ax.set_ylim(-0.02, 1.02)
    mp = G / "occlusion_runs" / "resnet_A_seed0_maps.npz"
    if mp.exists():
        m = np.load(mp, allow_pickle=True)
        idx = [i for i, v in enumerate(m["views"]) if v == "swapped"][:2]
        for k, i in enumerate(idx):
            for j, (arr, title, cmap) in enumerate(((m["occ"][i], "occlusion", "RdBu_r"), (m["cam_true"][i], "Grad-CAM (true)", "magma"))):
                a = fig.add_subplot(gs[1, 2 * k + j])
                v = np.abs(arr).max() or 1
                a.imshow(arr, cmap=cmap, vmin=-v if cmap == "RdBu_r" else 0, vmax=v)
                a.contour(m["pet_frac"][i], levels=[0.5], colors="lime", linewidths=0.8)
                a.set_xticks([]), a.set_yticks([])
                a.set_title(f"{m['ids'][i]}\n{title}" if j == 0 else title, fontsize=7)
        fig.text(0.02, 0.47, "c  Two flipped swapped images, 7×7 maps (red = region supports the true breed,\n"
                 "    blue = graying it out raises the score; green line = pet)", fontsize=8)
    fig.savefig(FIG / "fig19_occlusion_gradcam.png")
    plt.close(fig)
    return by, pooled


if __name__ == "__main__":
    out, lo, lf, chk, eff_gap, rec = probe_part()
    print(json.dumps(out["scores"], indent=1, default=float))
    print(chk)
    if (G / "multibg.csv").exists():
        print(multibg_part().round(4).T)
    if (G / "occlusion_runs").exists():
        by, pooled = occlusion_part()
        print(pooled.round(3).to_string())
