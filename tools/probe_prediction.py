"""Does the background probe predict background sensitivity on models it was not fitted on?

    python tools/probe_prediction.py

Answers the first point of the course feedback: "Test whether your background probe predicts sensitivity on a
model outside the nine ResNet-18 variants. Can you predict which model will suffer most before measuring its
accuracy on swapped images?"

Protocol (held-out test on the existing results; no new training):
  * fit set  = the nine pretrained ResNet-18 variants (A, p=0.25, B, p=1.0, gray, blur, CutMix, RRR λ=1, λ=10);
               this is the set on which the presentation reported r = 0.87;
  * test set = the eight models with another architecture or initialisation
               (ResNet-18 scratch A/B, ResNet-50 A/B, ConvNeXt-T A/B, Swin-T A/B).
  * main predictor (fixed in advance, as on the slide): linear regression gap ~ probe scene accuracy on the fit set,
    applied unchanged to the test set. Questions: does the predicted ranking match the measured one, and is the
    model predicted to suffer most the one that suffers most?
  * comparison diagnostics (exploratory, chosen after the main test): other numbers that can be computed without
    measuring accuracy on swapped images.

Caveat written into the report: the swapped accuracies of the eight test models were measured before this
analysis, so this is a retrospective held-out test, not a prospective one. Notebook 11 contains the prospective
version (new architecture, prediction pushed to GitHub before its swapped accuracy is computed).

Outputs: results/analysis/probe_prediction*.csv, report/figures/fig16_probe_heldout.png,
report/tables/probe_*.tex (tables and \\newcommand numbers used in the text).
"""
import itertools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bgbias.plotting import INK, INK2, RULE, use_style  # noqa: E402  (no torch needed)

RES = ROOT / "results" / "analysis"
FIG = ROOT / "report" / "figures"
TAB = ROOT / "report" / "tables"

FIT = ["resnet_A", "resnet_p025", "resnet_B", "resnet_p100", "resnet_gray", "resnet_blur", "resnet_cutmix",
       "resnet_rrr1", "resnet_rrr10"]
HELD_OUT = ["scratch_A", "scratch_B", "resnet50_A", "resnet50_B", "convnext_A", "convnext_B", "swin_A", "swin_B"]
FAMILY_PAIRS = [("scratch_A", "scratch_B"), ("resnet50_A", "resnet50_B"), ("convnext_A", "convnext_B"),
                ("swin_A", "swin_B")]
BEFORE = {"resnet": "imagenet_resnet18", "scratch": "random_resnet18", "resnet50": "imagenet_resnet50",
          "convnext": "imagenet_convnext_tiny", "swin": "imagenet_swin_t"}
LABEL = {
    "resnet_A": "ResNet-18 A", "resnet_p025": "ResNet-18 $p{=}0.25$", "resnet_B": "ResNet-18 B",
    "resnet_p100": "ResNet-18 $p{=}1$", "resnet_gray": "ResNet-18 gray", "resnet_blur": "ResNet-18 blur",
    "resnet_cutmix": "ResNet-18 CutMix", "resnet_rrr1": "ResNet-18 RRR $\\lambda{=}1$",
    "resnet_rrr10": "ResNet-18 RRR $\\lambda{=}10$",
    "scratch_A": "ResNet-18 scratch A", "scratch_B": "ResNet-18 scratch B", "resnet50_A": "ResNet-50 A",
    "resnet50_B": "ResNet-50 B", "convnext_A": "ConvNeXt-T A", "convnext_B": "ConvNeXt-T B", "swin_A": "Swin-T A",
    "swin_B": "Swin-T B",
}
PLAIN = {k: v.replace("$p{=}0.25$", "p=0.25").replace("$p{=}1$", "p=1").replace("$\\lambda{=}1$", "λ=1")
         .replace("$\\lambda{=}10$", "λ=10") for k, v in LABEL.items()}
LABEL_OFFSET = {"convnext_B": (-2, -15, "center"), "swin_B": (-4, 9, "center"), "scratch_B": (-6, 9, "center"),
                "resnet50_B": (7, -4, "left"), "scratch_A": (7, -3, "left")}
FAMILY_COLOR = {"scratch": "#8a5cc2", "resnet50": "#1baf7a", "convnext": "#d6455d", "swin": "#c48a12"}

# Diagnostics that need no accuracy on swapped images. The first one is the pre-specified test.
PREDICTORS = {
    "probe": ("Probe: scene accuracy (main test)", "probe"),
    "retained": ("Probe relative to the same network before fine-tuning", "retained"),
    "err_orig": ("Error on original images (1 $-$ accuracy)", "err_orig"),
    "shap_bg": ("Region Shapley: background share, original images", "shap_bg"),
    "gap_fg": ("Gap on fg-only images (edit, no new scene)", "gap_fg"),
    "acc_bg": ("Accuracy on bg-only images", "acc_bg"),
}


def load():
    probe = pd.read_csv(RES / "probing.csv", index_col=0)["mean"]
    runs = pd.read_csv(RES / "summary_per_run.csv", index_col=0)
    m = runs.groupby("model")[["acc_original", "acc_swapped", "acc_bgonly", "gap_swap", "gap_fg", "flip_swap"]].mean()
    shap = pd.read_csv(RES / "attribution_shapley_per_run.csv")
    shap = shap[shap.condition == "original"].groupby("model")["bg_share"].mean()
    df = m.loc[FIT + HELD_OUT].copy()
    df["probe"] = probe.loc[df.index]
    df["probe_before"] = [probe.loc[BEFORE[i.rsplit("_", 1)[0]]] for i in df.index]
    df["retained"] = df.probe / df.probe_before
    df["err_orig"] = 1 - df.acc_original
    df["shap_bg"] = shap.reindex(df.index)
    df["acc_bg"] = df.acc_bgonly
    df["set"] = ["fit" if i in FIT else "held-out" for i in df.index]
    return df


def exact_rank_test(x, y):
    """Spearman rho and Kendall tau with exact one-sided permutation p-values (H1: positive association)."""
    x, y = np.asarray(x), np.asarray(y)
    rho = stats.spearmanr(x, y).statistic
    tau = stats.kendalltau(x, y).statistic
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    perms = np.array(list(itertools.permutations(range(len(y)))))
    rho_null = np.array([stats.pearsonr(rx, ry[p]).statistic for p in perms])
    return rho, tau, float((rho_null >= rho - 1e-12).mean())


def pairwise_concordance(pred, true):
    pairs = list(itertools.combinations(range(len(true)), 2))
    ok = sum(np.sign(pred[i] - pred[j]) == np.sign(true[i] - true[j]) for i, j in pairs)
    return ok / len(pairs)


def evaluate(df, key, target="gap_swap"):
    """Fit target ~ predictor on the fit set, apply to the held-out set."""
    fit = df.loc[FIT].dropna(subset=[key])
    held = df.loc[HELD_OUT]
    slope, intercept, r_fit, _, _ = stats.linregress(fit[key], fit[target])
    pred = intercept + slope * held[key]
    true = held[target]
    rho, tau, p = exact_rank_test(pred, true)
    within = [(pred[a] > pred[b]) == (true[a] > true[b]) for a, b in FAMILY_PAIRS]
    return {
        "predictor": key, "target": target, "n_fit": len(fit), "r_fit": r_fit, "slope": slope,
        "intercept": intercept, "spearman_heldout": rho, "kendall_heldout": tau, "p_exact": p,
        "pairwise_concordance": pairwise_concordance(pred.to_numpy(), true.to_numpy()),
        "mae_pp": 100 * np.abs(pred - true).mean(),
        "predicted_worst": pred.idxmax(), "actual_worst": true.idxmax(),
        "top1_hit": pred.idxmax() == true.idxmax(),
        "rank_of_actual_worst": int(pred.rank(ascending=False)[true.idxmax()]),
        "within_family_correct": int(sum(within)),
    }, pred


def figure(df, pred):
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    fit = df.loc[FIT]
    res = stats.linregress(fit.probe, fit.gap_swap)
    xs = np.linspace(0.008, 0.075, 50)
    ax.plot(100 * xs, 100 * (res.intercept + res.slope * xs), "--", color=INK2, lw=1.3,
            label=f"fit on 9 ResNet-18 variants (r = {res.rvalue:.2f})")
    ax.scatter(100 * fit.probe, 100 * fit.gap_swap, s=36, color="#9a9994", zorder=3, label="fit set (ResNet-18)")
    for m in HELD_OUT:
        fam, var = m.rsplit("_", 1)
        c = FAMILY_COLOR[fam]
        ax.scatter(100 * df.at[m, "probe"], 100 * df.at[m, "gap_swap"], s=70, color=c, zorder=4,
                   marker="o" if var == "A" else "s", edgecolor="white", lw=0.8)
        ax.plot([100 * df.at[m, "probe"]] * 2, [100 * pred[m], 100 * df.at[m, "gap_swap"]], color=c, lw=1, alpha=0.6)
        dx, dy, ha = LABEL_OFFSET.get(m, (6, 2, "left"))
        ax.annotate(PLAIN[m], (100 * df.at[m, "probe"], 100 * df.at[m, "gap_swap"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=8, color=c, ha=ha)
    ax.set_xlabel("Background scene decoded from features (linear probe, %; chance 1.1%)")
    ax.set_ylabel("Accuracy drop on swapped images (p.p.)")
    ax.set_title("Held-out models vs the line fitted on ResNet-18")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_ylim(-1.2, 8.8)
    ax.grid(axis="x", visible=True, color="#ebeae6")

    ax = axes[1]
    held = df.loc[HELD_OUT]
    order = held.gap_swap.sort_values(ascending=False).index
    y = np.arange(len(order))
    ax.barh(y - 0.18, 100 * held.loc[order, "gap_swap"], height=0.34, color=INK, label="measured gap")
    ax.barh(y + 0.18, 100 * pred[order], height=0.34, color="#9a9994", label="predicted from probe")
    ax.set_yticks(y, [PLAIN[m] for m in order])
    ax.invert_yaxis()
    ax.set_xlabel("Gap (p.p.)")
    ax.set_title("Measured vs predicted, held-out models")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, color="#ebeae6")
    ax.legend(loc="lower right", fontsize=8)
    for s in ax.spines.values():
        s.set_color(RULE)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig16_probe_heldout.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def f(x, d=1):
    return f"{x:.{d}f}".replace("-", "$-$")


def main():
    df = load()
    rows, preds = [], {}
    for key in PREDICTORS:
        for target in ("gap_swap", "flip_swap"):
            r, p = evaluate(df, key, target)
            rows.append(r)
            if target == "gap_swap":
                preds[key] = p
    summary = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RES / "probe_prediction_summary.csv", index=False)
    per_model = df[["set", "probe", "probe_before", "retained", "acc_original", "gap_swap", "flip_swap"]].copy()
    per_model["gap_pred_probe"] = preds["probe"].reindex(per_model.index)
    per_model["rank_measured"] = df.loc[HELD_OUT, "gap_swap"].rank(ascending=False).reindex(per_model.index)
    per_model["rank_pred_probe"] = preds["probe"].rank(ascending=False).reindex(per_model.index)
    per_model.to_csv(RES / "probe_prediction.csv")
    figure(df, preds["probe"])

    # ---- LaTeX: per-model table for the held-out set
    lines = ["\\begin{tabular}{lrrrrr}", "\\toprule",
             "Held-out model & Probe (\\%) & Predicted gap & Measured gap & Rank pred. & Rank meas. \\\\",
             "\\midrule"]
    for m in df.loc[HELD_OUT].gap_swap.sort_values(ascending=False).index:
        lines.append(f"{LABEL[m]} & {f(100 * df.at[m, 'probe'])} & {f(100 * preds['probe'][m])} & "
                     f"{f(100 * df.at[m, 'gap_swap'])} & {int(per_model.at[m, 'rank_pred_probe'])} & "
                     f"{int(per_model.at[m, 'rank_measured'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "probe_heldout.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- LaTeX: predictor comparison (gap as target, flip rate in the last columns)
    g = summary[summary.target == "gap_swap"].set_index("predictor")
    fl = summary[summary.target == "flip_swap"].set_index("predictor")
    lines = ["\\begin{tabular}{lrrrcrr}", "\\toprule",
             " & \\multicolumn{5}{c}{Target: gap (p.p.)} & Target: flip \\\\",
             "\\cmidrule(lr){2-6}\\cmidrule(lr){7-7}",
             "Diagnostic (no swapped accuracy needed) & $r$ fit & $\\rho$ held-out & $p$ & Worst found & MAE & "
             "$\\rho$ held-out \\\\", "\\midrule"]
    for key, (label, _) in PREDICTORS.items():
        r = g.loc[key]
        hit = "yes" if r.top1_hit else f"no ({r.rank_of_actual_worst})"
        lines.append(f"{label} & {f(r.r_fit, 2)} & {f(r.spearman_heldout, 2)} & {r.p_exact:.3f} & {hit} & "
                     f"{f(r.mae_pp)} & {f(fl.loc[key, 'spearman_heldout'], 2)} \\\\")
        if key == "probe":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "probe_predictors.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- numbers quoted in the text
    p = g.loc["probe"]
    ret = g.loc["retained"]
    err = g.loc["err_orig"]
    macros = {
        "probeRfit": f(p.r_fit, 2), "probeSlope": f(p.slope, 2), "probeRho": f(p.spearman_heldout, 2),
        "probeTau": f(p.kendall_heldout, 2), "probeP": f"{p.p_exact:.3f}",
        "probeConc": f"{round(100 * p.pairwise_concordance)}", "probeMAE": f(p.mae_pp),
        "probeWithin": str(p.within_family_correct), "probePredWorst": PLAIN[p.predicted_worst],
        "probeActWorst": PLAIN[p.actual_worst], "probeRankWorst": str(p.rank_of_actual_worst),
        "probeRhoFlip": f(fl.loc["probe", "spearman_heldout"], 2),
        "probePredScratchA": f(100 * preds["probe"]["scratch_A"]),
        "probeMeasScratchA": f(100 * df.at["scratch_A", "gap_swap"]),
        "probeScratchA": f(100 * df.at["scratch_A", "probe"]),
        "probePredRfifty": f(100 * preds["probe"]["resnet50_A"]),
        "probeMeasRfifty": f(100 * df.at["resnet50_A", "gap_swap"]),
        "probeRfifty": f(100 * df.at["resnet50_A", "probe"]),
        "retRho": f(ret.spearman_heldout, 2), "retP": f"{ret.p_exact:.3f}",
        "retHit": "yes" if ret.top1_hit else "no", "retScratchA": f(df.at["scratch_A", "retained"], 2),
        "retResnetA": f(df.at["resnet_A", "retained"], 2), "retScratchB": f(df.at["scratch_B", "retained"], 2),
        "errRho": f(err.spearman_heldout, 2), "errP": f"{err.p_exact:.3f}",
        "probeRhoAll": f(stats.spearmanr(df.probe, df.gap_swap).statistic, 2),
    }
    (TAB / "numbers_probe.tex").write_text(
        "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n", encoding="utf-8")

    pd.set_option("display.width", 200)
    print(summary.round(3).to_string())
    print(per_model.round(4).to_string())


if __name__ == "__main__":
    main()
