"""Can the background probe predict a model's background sensitivity before it is measured? (G02 feedback)

The probe (notebook 05b) is the 5-fold accuracy of a linear classifier that reads the Places365 scene
category (87 classes) from a model's penultimate features on swapped test images. It uses no breed
labels and no accuracy, so it can be computed for a new model before its robustness gap is known.

Two prediction rules, both fitted only on models that already exist:

  raw     gap = a * probe + b, fitted on the nine pretrained ResNet-18 variants (the relationship
          reported in the paper, r = 0.87). Tested on the eight other configurations (leave-out) and
          on EfficientNet-B0, trained afterwards.
  norm    gap = a * probe / probe_ref + b, fitted on all 17 configurations, where probe_ref is the
          probe of the same network before fine-tuning (ImageNet weights; random weights for the
          from-scratch ResNet-18). The raw probe is not comparable across architectures because
          ImageNet features already hold very different amounts of scene information (10% for
          ResNet-18, 21% for Swin-T); dividing by the starting value measures how much of it
          fine-tuning kept. This rule was chosen after looking at the 17 configurations, so only
          EfficientNet-B0 tests it.

Each prediction comes with a 90% prediction interval from the fit's residuals (ordinary least squares).
All values are in percentage points / percent.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

R18_VARIANTS = ("resnet_A", "resnet_B", "resnet_blur", "resnet_cutmix", "resnet_gray",
                "resnet_p025", "resnet_p100", "resnet_rrr1", "resnet_rrr10")
# probe of the same network before fine-tuning, by model-name prefix
REFERENCE = {"resnet": "imagenet_resnet18", "resnet50": "imagenet_resnet50", "convnext": "imagenet_convnext_tiny",
             "swin": "imagenet_swin_t", "scratch": "random_resnet18", "effnet": "imagenet_efficientnet_b0"}


def family(model):
    return "resnet" if model in R18_VARIANTS else model.rsplit("_", 1)[0]


def load_table(probing_csv, summary_csv, models=None):
    """One row per configuration: probe, ref_probe, probe_norm (all %), gap and flip (pp, seed means)."""
    probing = pd.read_csv(probing_csv).set_index("model")["mean"] * 100
    s = pd.read_csv(summary_csv)
    g = s.groupby("model").agg(gap=("gap_swap", "mean"), gap_sd=("gap_swap", "std"),
                               flip=("flip_swap", "mean"), acc_original=("acc_original", "mean")) * 100
    t = g.join(probing.rename("probe"), how="inner")
    if models is not None:
        t = t.loc[[m for m in models if m in t.index]]
    t = t[[family(m) in REFERENCE for m in t.index]]
    t["ref_probe"] = [probing.get(REFERENCE[family(m)], np.nan) for m in t.index]
    t["probe_norm"] = t["probe"] / t["ref_probe"]
    return t


class Rule:
    """Least-squares line y = a x + b with a prediction interval."""

    def __init__(self, name, x, y, fitted_on):
        self.name, self.fitted_on = name, list(fitted_on)
        x, y = np.asarray(x, float), np.asarray(y, float)
        fit = stats.linregress(x, y)
        self.a, self.b, self.r, self.n = fit.slope, fit.intercept, fit.rvalue, len(x)
        resid = y - (self.a * x + self.b)
        self.s = np.sqrt((resid ** 2).sum() / (self.n - 2))
        self.x_mean, self.sxx = x.mean(), ((x - x.mean()) ** 2).sum()

    def predict(self, x, level=0.90):
        x = np.asarray(x, float)
        t = stats.t.ppf(0.5 + level / 2, self.n - 2)
        half = t * self.s * np.sqrt(1 + 1 / self.n + (x - self.x_mean) ** 2 / self.sxx)
        y = self.a * x + self.b
        return y, y - half, y + half

    def describe(self):
        return {"rule": self.name, "slope": self.a, "intercept": self.b, "r": self.r, "n": self.n,
                "residual_sd": self.s, "fitted_on": self.fitted_on}


def fit_rules(table):
    r18 = table.loc[[m for m in R18_VARIANTS if m in table.index]]
    return {"raw": Rule("raw: gap ~ probe (9 ResNet-18 variants)", r18["probe"], r18["gap"], r18.index),
            "norm": Rule("norm: gap ~ probe / probe before fine-tuning (17 configurations)",
                         table["probe_norm"], table["gap"], table.index)}


def leave_out_raw(table):
    """The raw rule, fitted on the nine ResNet-18 variants, applied to every other configuration."""
    rule = fit_rules(table)["raw"]
    out = table.loc[[m for m in table.index if m not in R18_VARIANTS], ["probe", "gap", "gap_sd"]].copy()
    out["pred"], out["lo90"], out["hi90"] = rule.predict(out["probe"])
    return out


def leave_family_out_norm(table):
    """The norm rule refitted without one family at a time and applied to that family (exploratory:
    the rule itself was chosen after seeing all 17 configurations)."""
    rows = []
    for f in sorted({family(m) for m in table.index}):
        train, test = table[[family(m) != f for m in table.index]], table[[family(m) == f for m in table.index]]
        rule = Rule("norm", train["probe_norm"], train["gap"], train.index)
        pred, lo, hi = rule.predict(test["probe_norm"])
        rows.append(pd.DataFrame({"family": f, "probe_norm": test["probe_norm"], "gap": test["gap"],
                                  "pred": pred, "lo90": lo, "hi90": hi}, index=test.index))
    return pd.concat(rows)


def ranking_scores(pred, actual):
    """Spearman and Pearson correlation, mean absolute error, and whether the model predicted to suffer
    most is the one that does."""
    pred, actual = pd.Series(pred), pd.Series(actual)
    return {"spearman": stats.spearmanr(pred, actual).statistic, "pearson": stats.pearsonr(pred, actual).statistic,
            "mae_pp": float((pred - actual).abs().mean()), "predicted_worst": pred.idxmax(),
            "actual_worst": actual.idxmax(), "n": len(pred)}


def preregister(new_probes, table, out_path, note=""):
    """Predictions for new models from their probes only. new_probes: {model: probe in %}, plus the
    untuned reference under its REFERENCE name. Writes JSON and returns it. Call before any
    accuracy on swapped images is computed for these models."""
    rules = fit_rules(table)
    ref = new_probes[REFERENCE[family(next(m for m in new_probes if m in ("effnet_A", "effnet_B")))]]
    preds = {}
    for m, probe in new_probes.items():
        if m.startswith(("imagenet_", "random_")):
            continue
        entry = {"probe": probe, "ref_probe": ref, "probe_norm": probe / ref}
        for key, x in (("raw", probe), ("norm", probe / ref)):
            y, lo, hi = rules[key].predict([x])
            entry[f"pred_{key}"], entry[f"lo90_{key}"], entry[f"hi90_{key}"] = float(y[0]), float(lo[0]), float(hi[0])
        # rank among the 17 existing configurations by the norm rule (1 = largest gap)
        existing = rules["norm"].predict(table["probe_norm"])[0]
        entry["norm_rank_among_existing"] = int((existing > entry["pred_norm"]).sum()) + 1
        preds[m] = entry
    record = {"note": note, "rules": {k: r.describe() for k, r in rules.items()}, "predictions": preds,
              "direction": "gap(effnet_A) > gap(effnet_B)" if {"effnet_A", "effnet_B"} <= set(preds) else None,
              "created_utc": pd.Timestamp.utcnow().isoformat()}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(record, indent=1, default=float))
    return record


def check(record, measured):
    """measured: {model: gap in pp}. Did each prediction fall inside its 90% interval?"""
    rows = []
    for m, e in record["predictions"].items():
        if m not in measured:
            continue
        for key in ("raw", "norm"):
            rows.append({"model": m, "rule": key, "pred": e[f"pred_{key}"], "lo90": e[f"lo90_{key}"],
                         "hi90": e[f"hi90_{key}"], "gap": measured[m],
                         "inside_90": e[f"lo90_{key}"] <= measured[m] <= e[f"hi90_{key}"]})
    return pd.DataFrame(rows)
