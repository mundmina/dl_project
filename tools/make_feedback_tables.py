"""LaTeX tables and quoted numbers for the feedback section of the report (notebook 11 results).

    python tools/make_feedback_tables.py

Reads results/feedback/*.csv. For every part whose results exist, writes report/tables/fb_<part>.tex and fills its
numbers in report/tables/numbers_feedback.tex; numbers of parts that have not been run stay \\pending.
report/tables/numbers_feedback_pending.tex (all numbers \\pending) is always rewritten, so the report compiles
before notebook 11 has run. Verdicts follow the criteria stated in the report before the experiments were run.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
FB = ROOT / "results" / "feedback"
TAB = ROOT / "report" / "tables"
P = "\\pending{}"

KEYS = """
fbProsN fbProsRhoProbe fbProsRhoRet fbProsWorstMeas fbProsWorstProbe fbProsWorstRet fbProsMAEProbe fbProsMAERet
fbProsHitProbe fbProsHitRet fbProsWithin
fbEditA fbEditALo fbEditAHi fbSceneA fbSceneALo fbSceneAHi fbSmeALo fbSmeAHi fbExactA fbInpaintA fbEditB fbSceneB
fbSwapMeanA fbSwapMeanB fbWorstA fbWorstB fbFlipAnyA fbFlipAnyB fbFlipMeanA fbFlipMeanB fbDispA fbDispALo fbDispAHi
fbDispB fbTopTenA fbNeverA fbNeverB fbHalfA fbBgVarA fbFlipAnyDiff fbFlipAnyDiffLo fbFlipAnyDiffHi fbWorstDiff
fbWorstDiffLo fbWorstDiffHi fbSilConv fbSilConvLo fbSilConvHi fbSilSwin fbSilSwinLo fbSilSwinHi fbBgInpConv
fbBgOnlyConv fbBgInpSwin fbBgOnlySwin fbCatTop fbCatTopHarm fbCatCorrAB fbCatCorrArch fbEditMax fbEditMaxModel
fbHfourVerdict fbHfiveVerdict fbHfiveBVerdict fbSilVerdict
fbOccNA fbOccNB fbCamBgA fbOccBgA fbOccMinusCamA fbOccMinusCamALo fbOccMinusCamAHi fbOrigCamBgA fbOrigOccBgA
fbRhoA fbRhoBgA fbRhoPetA fbTopTenOvA fbAucOccA fbAucCamA fbAucCamContrastA fbAucRandA fbAucDiffALo fbAucDiffAHi
fbGcEffA fbRestoreBgA fbRestorePetA fbOneBgA fbOnePetA fbCamBgB fbOccBgB fbOccMinusCamB fbOccMinusCamBLo
fbOccMinusCamBHi fbHsixaVerdict fbHsixbVerdict
""".split()

LABEL = {
    "resnet_A": "ResNet-18 A", "resnet_p025": "ResNet-18 $p{=}0.25$", "resnet_B": "ResNet-18 B",
    "resnet_p100": "ResNet-18 $p{=}1$", "resnet_gray": "ResNet-18 gray", "resnet_blur": "ResNet-18 blur",
    "resnet_cutmix": "ResNet-18 CutMix", "resnet_rrr1": "ResNet-18 RRR $\\lambda{=}1$",
    "resnet_rrr10": "ResNet-18 RRR $\\lambda{=}10$", "scratch_A": "Scratch A", "scratch_B": "Scratch B",
    "resnet50_A": "ResNet-50 A", "resnet50_B": "ResNet-50 B", "convnext_A": "ConvNeXt-T A",
    "convnext_B": "ConvNeXt-T B", "swin_A": "Swin-T A", "swin_B": "Swin-T B",
    "effnet_A": "EfficientNet-B0 A", "effnet_B": "EfficientNet-B0 B", "mobilenet_A": "MobileNetV3-L A",
    "mobilenet_B": "MobileNetV3-L B", "densenet_A": "DenseNet-121 A", "densenet_B": "DenseNet-121 B",
    "vit_A": "ViT-B/16 A", "vit_B": "ViT-B/16 B",
}
ORDER = list(LABEL)


def f(x, d=1, scale=100):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{scale * x:.{d}f}".replace("-", "$-$")


def verdict(lo, supported_if_above=0.0):
    return "supported" if lo > supported_if_above else "not supported"


def write(name, lines):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def boot_lookup(df):
    return {(r.model, r.metric): (r.estimate, r.ci_low, r.ci_high) for r in df.itertuples()}


def part_a(mac):
    path = FB / "prospective_results.csv"
    if not path.exists():
        return
    res = pd.read_csv(path)
    m = res.groupby("model")[["probe", "probe_before", "pred_gap_probe", "pred_gap_retained", "gap_swap",
                              "flip_swap", "acc_original"]].mean()
    m = m.sort_values("gap_swap", ascending=False)
    lines = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
             "New model & Probe (\\%) & Before (\\%) & Pred.\\ line & Pred.\\ relative & Measured gap & Original (\\%) \\\\",
             "\\midrule"]
    for k, r in m.iterrows():
        lines.append(f"{LABEL.get(k, k)} & {f(r.probe)} & {f(r.probe_before)} & {f(r.pred_gap_probe)} & "
                     f"{f(r.pred_gap_retained)} & {f(r.gap_swap)} & {f(r.acc_original)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("fb_prospective", lines)
    pairs = [(a, a[:-1] + "B") for a in m.index if a.endswith("_A") and a[:-1] + "B" in m.index]
    within = sum((m.at[a, "pred_gap_probe"] > m.at[b, "pred_gap_probe"]) == (m.at[a, "gap_swap"] > m.at[b, "gap_swap"])
                 for a, b in pairs)
    mac.update({
        "fbProsN": str(len(m)),
        "fbProsRhoProbe": f(stats.spearmanr(m.pred_gap_probe, m.gap_swap).statistic, 2, 1),
        "fbProsRhoRet": f(stats.spearmanr(m.pred_gap_retained, m.gap_swap).statistic, 2, 1),
        "fbProsWorstMeas": LABEL.get(m.gap_swap.idxmax()), "fbProsWorstProbe": LABEL.get(m.pred_gap_probe.idxmax()),
        "fbProsWorstRet": LABEL.get(m.pred_gap_retained.idxmax()),
        "fbProsMAEProbe": f((m.pred_gap_probe - m.gap_swap).abs().mean()),
        "fbProsMAERet": f((m.pred_gap_retained - m.gap_swap).abs().mean()),
        "fbProsHitProbe": "yes" if m.pred_gap_probe.idxmax() == m.gap_swap.idxmax() else "no",
        "fbProsHitRet": "yes" if m.pred_gap_retained.idxmax() == m.gap_swap.idxmax() else "no",
        "fbProsWithin": f"{within} of {len(pairs)}",
    })


def part_b(mac):
    path = FB / "multibg_summary_per_run.csv"
    if not path.exists():
        return
    runs = pd.read_csv(path, index_col=0)
    m = runs.groupby("model").mean(numeric_only=True)
    bt = boot_lookup(pd.read_csv(FB / "multibg_bootstrap.csv"))
    lines = ["\\begin{tabular}{lrrrrrrrr}", "\\toprule",
             "Model & Original & Paste-back & Swap (mean of 10) & Editing gap & Scene gap & Worst of 10 & "
             "Any flip & Dispersion \\\\", "\\midrule"]
    for k in [x for x in ORDER if x in m.index]:
        r = m.loc[k]
        e = bt.get((k, "edit_gap"), (np.nan,) * 3)
        s = bt.get((k, "scene_gap"), (np.nan,) * 3)
        lines.append(f"{LABEL[k]} & {f(r.acc_original)} & {f(r.acc_pasteback_lowres)} & {f(r.acc_swap_mean)} & "
                     f"{f(e[0])} [{f(e[1])}, {f(e[2])}] & {f(s[0])} [{f(s[1])}, {f(s[2])}] & {f(r.acc_worst_of_k)} & "
                     f"{f(r.flip_any)} & {f(r.dispersion, 1, 1)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("fb_multibg", lines)

    harm = pd.read_csv(FB / "multibg_category_harm.csv")
    hp = harm.pivot(index="category", columns="model", values="harm")
    if "resnet_A" in hp:
        top = hp.sort_values("resnet_A", ascending=False).head(6)
        a_models = [c for c in hp.columns if c.endswith("_A")]
        lines = ["\\begin{tabular}{lrrr}", "\\toprule",
                 "Background scene (test pool) & ResNet-18 A & ResNet-18 B & Mean of all A models \\\\", "\\midrule"]
        for cat, r in top.iterrows():
            name = cat.strip("/").split("/", 1)[-1].replace("_", " ").replace("/", ", ")
            lines.append(f"{name} & {f(r.resnet_A)} & {f(r.get('resnet_B', np.nan))} & {f(r[a_models].mean())} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        write("fb_categories", lines)
        mac["fbCatTop"] = top.index[0].strip("/").split("/", 1)[-1].replace("_", " ").replace("/", ", ")
        mac["fbCatTopHarm"] = f(top.resnet_A.iloc[0])
        if "resnet_B" in hp:
            mac["fbCatCorrAB"] = f(stats.spearmanr(hp.resnet_A, hp.resnet_B).statistic, 2, 1)
        if "convnext_A" in hp:
            mac["fbCatCorrArch"] = f(stats.spearmanr(hp.resnet_A, hp.convnext_A).statistic, 2, 1)

    def g(model, metric, i=0):
        return bt.get((model, metric), (np.nan,) * 3)[i]

    if "resnet_A" in m.index:
        a = m.loc["resnet_A"]
        mac.update({
            "fbEditA": f(g("resnet_A", "edit_gap")), "fbEditALo": f(g("resnet_A", "edit_gap", 1)),
            "fbEditAHi": f(g("resnet_A", "edit_gap", 2)), "fbSceneA": f(g("resnet_A", "scene_gap")),
            "fbSceneALo": f(g("resnet_A", "scene_gap", 1)), "fbSceneAHi": f(g("resnet_A", "scene_gap", 2)),
            "fbSmeALo": f(g("resnet_A", "scene_minus_edit", 1)), "fbSmeAHi": f(g("resnet_A", "scene_minus_edit", 2)),
            "fbExactA": f(a.edit_gap_exact), "fbInpaintA": f(a.edit_gap_inpaint),
            "fbSwapMeanA": f(a.acc_swap_mean), "fbWorstA": f(a.acc_worst_of_k), "fbFlipAnyA": f(a.flip_any),
            "fbFlipMeanA": f(a.flip_mean), "fbDispA": f(g("resnet_A", "dispersion"), 1, 1),
            "fbDispALo": f(g("resnet_A", "dispersion", 1), 1, 1), "fbDispAHi": f(g("resnet_A", "dispersion", 2), 1, 1),
            "fbTopTenA": f(a.flip_share_top10, 0), "fbNeverA": f(a.pets_never_flip), "fbHalfA": f(a.pets_flip_half),
            "fbBgVarA": f(a.bg_var_share, 0),
            "fbHfourVerdict": verdict(g("resnet_A", "scene_minus_edit", 1)),
            "fbHfiveVerdict": verdict(g("resnet_A", "dispersion", 1), 1.0),
        })
    if "resnet_B" in m.index:
        b = m.loc["resnet_B"]
        mac.update({"fbEditB": f(b.edit_gap), "fbSceneB": f(b.scene_gap), "fbSwapMeanB": f(b.acc_swap_mean),
                    "fbWorstB": f(b.acc_worst_of_k), "fbFlipAnyB": f(b.flip_any), "fbFlipMeanB": f(b.flip_mean),
                    "fbDispB": f(g("resnet_B", "dispersion"), 1, 1), "fbNeverB": f(b.pets_never_flip)})
    key = "resnet_A - resnet_B"
    if (key, "flip_any_A_minus_B") in bt:
        e, lo, hi = bt[(key, "flip_any_A_minus_B")]
        mac.update({"fbFlipAnyDiff": f(e), "fbFlipAnyDiffLo": f(lo), "fbFlipAnyDiffHi": f(hi),
                    "fbHfiveBVerdict": verdict(lo)})
        e, lo, hi = bt[(key, "worst_B_minus_A")]
        mac.update({"fbWorstDiff": f(e), "fbWorstDiffLo": f(lo), "fbWorstDiffHi": f(hi)})
    sil = []
    for model, tag in (("convnext_A", "Conv"), ("swin_A", "Swin")):
        if (model, "bgonly_minus_bginpaint") in bt:
            e, lo, hi = bt[(model, "bgonly_minus_bginpaint")]
            mac.update({f"fbSil{tag}": f(e), f"fbSil{tag}Lo": f(lo), f"fbSil{tag}Hi": f(hi),
                        f"fbBgInp{tag}": f(m.at[model, "acc_bg_inpaint"])})
            sil.append(lo)
    for model, tag in (("convnext_A", "Conv"), ("swin_A", "Swin")):
        sm = ROOT / "results" / "analysis" / "summary_per_run.csv"
        if sm.exists() and model in m.index:
            main = pd.read_csv(sm, index_col=0)
            mac[f"fbBgOnly{tag}"] = f(main[main.model == model].acc_bgonly.mean())
    if sil:
        mac["fbSilVerdict"] = "supported" if all(lo > 0 for lo in sil) else "not supported"
    edits = {k: g(k, "edit_gap") for k in m.index}
    if edits:
        worst = max(edits, key=lambda k: abs(edits[k]) if not np.isnan(edits[k]) else -1)
        mac["fbEditMax"] = f(edits[worst])
        mac["fbEditMaxModel"] = LABEL.get(worst, worst)


def part_c(mac):
    path = FB / "occlusion_bootstrap.csv"
    if not path.exists():
        return
    bt = boot_lookup(pd.read_csv(path))
    n = pd.read_csv(path).groupby("model").n.max()

    def g(model, metric, i=0):
        return bt.get((model, metric), (np.nan,) * 3)[i]

    models = [x for x in ("resnet_A", "resnet_B") if x in n.index]
    rows = [
        ("Flipped images analysed", lambda k: str(int(n[k]))),
        ("Grad-CAM mass on background (wrong breed)", lambda k: f(g(k, "cam_bg_share"), 0)),
        ("Occlusion support on background (wrong breed)", lambda k: f(g(k, "occ_bg_share"), 0)),
        ("Difference occlusion $-$ Grad-CAM [95\\% CI]",
         lambda k: f"{f(g(k, 'occ_minus_cam_bg_share'), 0)} [{f(g(k, 'occ_minus_cam_bg_share', 1), 0)}, "
                   f"{f(g(k, 'occ_minus_cam_bg_share', 2), 0)}]"),
        ("Same images before the swap: Grad-CAM / occlusion on background",
         lambda k: f"{f(g(k, 'orig_cam_bg_share'), 0)} / {f(g(k, 'orig_occ_bg_share'), 0)}"),
        ("Spearman $\\rho$ Grad-CAM vs occlusion, all / bg / pet patches",
         lambda k: f"{f(g(k, 'rho_all'), 2, 1)} / {f(g(k, 'rho_bg'), 2, 1)} / {f(g(k, 'rho_pet'), 2, 1)}"),
        ("Top-10 patch overlap", lambda k: f(g(k, "top10_overlap"), 0)),
        ("Restoration AUC, background: occlusion / Grad-CAM / random",
         lambda k: f"{f(g(k, 'auc_bg_occ'), 0)} / {f(g(k, 'auc_bg_cam'), 0)} / {f(g(k, 'auc_bg_random'), 0)}"),
        ("Restoration AUC, pet: occlusion / Grad-CAM / random",
         lambda k: f"{f(g(k, 'auc_pet_occ'), 0)} / {f(g(k, 'auc_pet_cam'), 0)} / {f(g(k, 'auc_pet_random'), 0)}"),
        ("True breed back when the whole background is grayed", lambda k: f(g(k, "restored_mask_bg"), 0)),
        ("True breed back when one background / one pet patch is grayed",
         lambda k: f"{f(g(k, 'restored_one_bg_patch'), 0)} / {f(g(k, 'restored_one_pet_patch'), 0)}"),
    ]
    lines = ["\\begin{tabular}{l" + "r" * len(models) + "}", "\\toprule",
             "Quantity (\\% unless stated) & " + " & ".join(LABEL[k] for k in models) + " \\\\", "\\midrule"]
    for label, fn in rows:
        lines.append(label + " & " + " & ".join(fn(k) for k in models) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("fb_occlusion", lines)
    if "resnet_A" in n.index:
        k = "resnet_A"
        occ, cam, rnd = g(k, "auc_bg_occ"), g(k, "auc_bg_cam"), g(k, "auc_bg_random")
        mac.update({
            "fbOccNA": str(int(n[k])), "fbCamBgA": f(g(k, "cam_bg_share"), 0), "fbOccBgA": f(g(k, "occ_bg_share"), 0),
            "fbOccMinusCamA": f(g(k, "occ_minus_cam_bg_share"), 0),
            "fbOccMinusCamALo": f(g(k, "occ_minus_cam_bg_share", 1), 0),
            "fbOccMinusCamAHi": f(g(k, "occ_minus_cam_bg_share", 2), 0),
            "fbOrigCamBgA": f(g(k, "orig_cam_bg_share"), 0), "fbOrigOccBgA": f(g(k, "orig_occ_bg_share"), 0),
            "fbRhoA": f(g(k, "rho_all"), 2, 1), "fbRhoBgA": f(g(k, "rho_bg"), 2, 1), "fbRhoPetA": f(g(k, "rho_pet"), 2, 1),
            "fbTopTenOvA": f(g(k, "top10_overlap"), 0), "fbAucOccA": f(occ, 0), "fbAucCamA": f(cam, 0),
            "fbAucCamContrastA": f(g(k, "auc_bg_camcontrast"), 0), "fbAucRandA": f(rnd, 0),
            "fbAucDiffALo": f(g(k, "auc_bg_occ_minus_cam", 1), 0), "fbAucDiffAHi": f(g(k, "auc_bg_occ_minus_cam", 2), 0),
            "fbGcEffA": f((cam - rnd) / (occ - rnd), 0) if occ != rnd else "--",
            "fbRestoreBgA": f(g(k, "restored_mask_bg"), 0), "fbRestorePetA": f(g(k, "restored_mask_pet"), 0),
            "fbOneBgA": f(g(k, "restored_one_bg_patch"), 0), "fbOnePetA": f(g(k, "restored_one_pet_patch"), 0),
            "fbHsixaVerdict": verdict(g(k, "occ_minus_cam_bg_share", 1)),
            "fbHsixbVerdict": verdict(g(k, "auc_bg_occ_minus_cam", 1)),
        })
    if "resnet_B" in n.index:
        k = "resnet_B"
        mac.update({"fbOccNB": str(int(n[k])), "fbCamBgB": f(g(k, "cam_bg_share"), 0),
                    "fbOccBgB": f(g(k, "occ_bg_share"), 0), "fbOccMinusCamB": f(g(k, "occ_minus_cam_bg_share"), 0),
                    "fbOccMinusCamBLo": f(g(k, "occ_minus_cam_bg_share", 1), 0),
                    "fbOccMinusCamBHi": f(g(k, "occ_minus_cam_bg_share", 2), 0)})


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "numbers_feedback_pending.tex").write_text(
        "\n".join(f"\\newcommand{{\\{k}}}{{{P}}}" for k in KEYS) + "\n", encoding="utf-8")
    mac = {k: P for k in KEYS}
    for part in (part_a, part_b, part_c):
        part(mac)
    unknown = set(mac) - set(KEYS)
    assert not unknown, unknown
    filled = sum(v != P for v in mac.values())
    if filled:
        (TAB / "numbers_feedback.tex").write_text(
            "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()) + "\n", encoding="utf-8")
    print(f"{filled} of {len(KEYS)} feedback numbers filled")


if __name__ == "__main__":
    main()
