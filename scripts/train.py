"""Stage 2: tune, ensemble, calibrate, pick thresholds, explain, and export the production bundle.

    python scripts/train.py [--trials 40]

Outputs
  artifacts/landslide_model.joblib   production bundle loaded by landslide.predictor
  reports/metrics.json               all CV metrics (spatial CV = headline numbers)
  reports/*.png                      ROC / PR / calibration / importance plots
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, precision_recall_curve, roc_auc_score, roc_curve

from landslide import __version__
from landslide.calibration import fit_calibrator
from landslide.config import ARTIFACT_DIR, REPORT_DIR, RISK_BANDS
from landslide.data import load_dataset, make_folds
from landslide.ensemble import LandslideEnsemble
from landslide.features import LandslideFeatureBuilder
from landslide.metrics import choose_threshold, classification_report, pair_accuracy
from landslide.models import build_estimator

optuna.logging.set_verbosity(optuna.logging.WARNING)
EPS = 1e-6


# ----------------------------------------------------------------------------- search spaces
def space(name: str, t: optuna.Trial) -> dict:
    if name == "lightgbm":
        return dict(n_estimators=t.suggest_int("n_estimators", 300, 1500, step=100),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.08, log=True),
                    num_leaves=t.suggest_int("num_leaves", 8, 96, log=True),
                    min_child_samples=t.suggest_int("min_child_samples", 10, 120, log=True),
                    subsample=t.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0),
                    reg_lambda=t.suggest_float("reg_lambda", 1e-3, 30, log=True),
                    reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True))
    if name == "xgboost":
        return dict(n_estimators=t.suggest_int("n_estimators", 300, 1500, step=100),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.08, log=True),
                    max_depth=t.suggest_int("max_depth", 3, 9),
                    min_child_weight=t.suggest_float("min_child_weight", 1, 30, log=True),
                    subsample=t.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0),
                    gamma=t.suggest_float("gamma", 1e-3, 5, log=True),
                    reg_lambda=t.suggest_float("reg_lambda", 1e-2, 30, log=True))
    if name == "catboost":
        return dict(iterations=t.suggest_int("iterations", 400, 1500, step=100),
                    learning_rate=t.suggest_float("learning_rate", 0.02, 0.1, log=True),
                    depth=t.suggest_int("depth", 4, 8),
                    l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1, 30, log=True),
                    random_strength=t.suggest_float("random_strength", 0.1, 5, log=True),
                    bagging_temperature=t.suggest_float("bagging_temperature", 0, 2))
    if name == "extra_trees":
        return dict(n_estimators=t.suggest_int("n_estimators", 300, 1000, step=100),
                    min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 10),
                    max_features=t.suggest_float("max_features", 0.2, 0.9))
    raise KeyError(name)


class FoldCache:
    """Feature matrices per fold, fit on the training part only; reused across all trials."""

    def __init__(self, df, folds):
        self.y = df["label"].to_numpy()
        self.items = []
        for tr, te in folds:
            fb = LandslideFeatureBuilder().fit(df.iloc[tr])
            self.items.append((tr, te, fb.transform(df.iloc[tr]), fb.transform(df.iloc[te])))

    def oof(self, name, params):
        oof = np.full(len(self.y), np.nan)
        for tr, te, Xtr, Xte in self.items:
            m = build_estimator(name, params)
            m.fit(Xtr, self.y[tr])
            oof[te] = m.predict_proba(Xte)[:, 1]
        return oof


def tune(cache: FoldCache, name: str, n_trials: int):
    def objective(t):
        p = cache.oof(name, space(name, t))
        return log_loss(cache.y, np.clip(p, EPS, 1 - EPS))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, catch=(Exception,))
    return study.best_params, study.best_value


# ----------------------------------------------------------------------------- plots
def plot_all(y, curves: dict, cal_p, importance: pd.Series):
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for lbl, p in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, label=f"{lbl} (AUC {roc_auc_score(y, p):.3f})")
        pr, rc, _ = precision_recall_curve(y, p)
        ax[1].plot(rc, pr, label=lbl)
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(title="ROC — spatial CV (out-of-fold)", xlabel="False positive rate", ylabel="True positive rate")
    ax[1].set(title="Precision–Recall — spatial CV", xlabel="Recall", ylabel="Precision")
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    for lbl, p in [("uncalibrated ensemble", curves["ensemble"]), ("calibrated", cal_p)]:
        fy, fx = calibration_curve(y, p, n_bins=12, strategy="quantile")
        ax[2].plot(fx, fy, "o-", label=lbl)
    ax[2].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[2].set(title="Reliability", xlabel="Predicted probability", ylabel="Observed frequency")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "evaluation_curves.png", dpi=130)
    plt.close(fig)

    top = importance.head(25)[::-1]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(top.index, top.values, color="#3a6ea5")
    ax.set(title="Global feature importance (mean |SHAP|, LightGBM)", xlabel="mean |SHAP value|")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "feature_importance.png", dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main(n_trials: int):
    t0 = time.time()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    y = df["label"].to_numpy()
    src = df["event_id"].map(df[df.label == 1].set_index("event_id")["static_source"]).to_numpy()
    folds = make_folds(df, "spatial")
    cache = FoldCache(df, folds)
    print(f"Fold features cached in {time.time() - t0:.0f}s", flush=True)

    # 1) Hyper-parameter search (Optuna TPE, objective = spatial-CV log loss).
    budgets = {"lightgbm": n_trials, "xgboost": n_trials, "catboost": max(1, n_trials // 3),
               "extra_trees": max(1, n_trials // 3)}
    tuned, oofs, per_model = {}, {}, {}
    for name, nt in budgets.items():
        ts = time.time()
        params, best = tune(cache, name, nt)
        tuned[name] = params
        oofs[name] = cache.oof(name, params)
        per_model[name] = classification_report(y, oofs[name]) | {"pair_acc": pair_accuracy(df, oofs[name])}
        print(f"[{name}] {nt} trials, logloss={best:.4f} AUC={per_model[name]['roc_auc']:.4f} "
              f"({time.time() - ts:.0f}s) {params}", flush=True)

    # 2) Ensembling: simple mean, hill-climb weights, and logistic stacking — all judged on OOF.
    names = list(oofs)
    P = np.column_stack([oofs[n] for n in names])
    logit = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
    cand = {"mean": P.mean(axis=1)}
    w = np.zeros(len(names))
    best_ll = np.inf
    for _ in range(40):  # Caruana greedy ensemble selection with replacement
        scores = []
        for j in range(len(names)):
            w2 = w.copy(); w2[j] += 1
            scores.append(log_loss(y, np.clip(P @ (w2 / w2.sum()), EPS, 1 - EPS)))
        j = int(np.argmin(scores))
        if scores[j] >= best_ll - 1e-6 and w.sum() > 0:
            break
        best_ll = scores[j]; w[j] += 1
    hill_w = w / w.sum()
    cand["hill_climb"] = P @ hill_w
    # Stacking evaluated with a second, nested CV over the same spatial folds.
    stack_oof = np.full(len(y), np.nan)
    for tr, te in folds:
        lr = LogisticRegression(C=1.0).fit(logit(P[tr]), y[tr])
        stack_oof[te] = lr.predict_proba(logit(P[te]))[:, 1]
    cand["stacking"] = stack_oof
    ens_scores = {k: log_loss(y, np.clip(v, EPS, 1 - EPS)) for k, v in cand.items()}
    best_single = min(names, key=lambda n: per_model[n]["log_loss"])
    ens_scores[f"single:{best_single}"] = per_model[best_single]["log_loss"]
    print("Ensemble log-loss:", {k: round(v, 4) for k, v in ens_scores.items()}, flush=True)
    method = min(ens_scores, key=ens_scores.get)
    if method.startswith("single:"):
        weights = {n: float(n == best_single) for n in names}; ens_oof = oofs[best_single]
    elif method == "stacking":
        weights = None; ens_oof = stack_oof
    elif method == "hill_climb":
        weights = dict(zip(names, map(float, hill_w))); ens_oof = cand["hill_climb"]
    else:
        weights = {n: 1 / len(names) for n in names}; ens_oof = cand["mean"]
    stacker = LogisticRegression(C=1.0).fit(logit(P), y) if method == "stacking" else None
    print(f"Chosen combiner: {method} weights={weights}", flush=True)

    # 3) Calibration: compare isotonic / Platt / beta, each scored with spatial-fold cross-fitting.
    cal_scores, cal_oofs = {}, {}
    for kind in ["none", "platt", "isotonic", "beta"]:
        out = np.full(len(y), np.nan)
        for tr, te in folds:
            out[te] = fit_calibrator(kind, ens_oof[tr], y[tr]).predict(ens_oof[te])
        cal_oofs[kind] = out
        cal_scores[kind] = classification_report(y, out)
    cal_kind = min(cal_scores, key=lambda k: cal_scores[k]["brier"] + cal_scores[k]["ece"])
    calibrator = fit_calibrator(cal_kind, ens_oof, y)
    cal_oof = cal_oofs[cal_kind]
    print("Calibration (brier/ece):", {k: (round(v['brier'], 4), round(v['ece'], 4)) for k, v in cal_scores.items()},
          "->", cal_kind, flush=True)

    # 4) Operating thresholds on calibrated OOF.
    thr_f1 = choose_threshold(y, cal_oof, "f1")
    thr_safe = choose_threshold(y, cal_oof, "recall", min_recall=0.90)
    final_metrics = {
        "at_f1_threshold": classification_report(y, cal_oof, thr_f1),
        "at_safety_threshold_recall90": classification_report(y, cal_oof, thr_safe),
        "pair_accuracy": pair_accuracy(df, cal_oof),
        "by_static_source": {s: {"events": int((src == s).sum() // 2),
                                 "roc_auc": float(roc_auc_score(y[src == s], cal_oof[src == s]))}
                             for s in ["d2", "gee"]},
    }
    print(json.dumps(final_metrics, indent=1), flush=True)

    # 5) Refit every tuned model on ALL data and build the production ensemble.
    fb = LandslideFeatureBuilder().fit(df)
    Xall = fb.transform(df)
    fitted = {n: build_estimator(n, tuned[n]).fit(Xall, y) for n in names}
    ens = LandslideEnsemble(feature_builder=fb, models=fitted, weights=weights, stacker=stacker,
                            calibrator=calibrator, thresholds={"f1": thr_f1, "safety": thr_safe},
                            risk_bands=RISK_BANDS)

    # 6) Explainability (SHAP on the LightGBM member).
    import shap
    sample = Xall.sample(min(3000, len(Xall)), random_state=0)
    sv = shap.TreeExplainer(fitted["lightgbm"]).shap_values(sample)
    sv = sv[1] if isinstance(sv, list) else sv
    importance = pd.Series(np.abs(sv).mean(axis=0), index=Xall.columns).sort_values(ascending=False)
    ens.global_importance = importance.to_dict()

    plot_all(y, {**{n: oofs[n] for n in names}, "ensemble": ens_oof}, cal_oof, importance)
    bundle = {
        "model": ens,
        "version": __version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_train_rows": int(len(df)),
        "feature_names": list(Xall.columns),
        "tuned_params": tuned,
        "combiner": method,
        "calibration": cal_kind,
    }
    joblib.dump(bundle, ARTIFACT_DIR / "landslide_model.joblib", compress=3)
    report = {
        "validation": "5-fold StratifiedGroupKFold over 1-degree spatial blocks (pairs and regions held out together)",
        "per_model_oof": per_model,
        "ensemble_logloss": ens_scores,
        "combiner": method, "weights": weights,
        "calibration_comparison": cal_scores, "calibration": cal_kind,
        "final": final_metrics, "tuned_params": tuned,
        "top_features": dict(list(importance.round(4).items())[:20]),
        "train_seconds": round(time.time() - t0),
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"Saved bundle + report in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    main(ap.parse_args().trials)
