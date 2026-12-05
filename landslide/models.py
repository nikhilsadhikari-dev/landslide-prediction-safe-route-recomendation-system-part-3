"""Candidate model zoo. Every entry is a full Pipeline(features -> [scaling] -> estimator)."""
from __future__ import annotations

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .config import RANDOM_SEED
from .features import LandslideFeatureBuilder

S = RANDOM_SEED


def _pipe(est, scale: bool = False, **fb_kwargs) -> Pipeline:
    steps = [("features", LandslideFeatureBuilder(**fb_kwargs))]
    if scale:
        steps += [("quantile", QuantileTransformer(output_distribution="normal", n_quantiles=500,
                                                   random_state=S)),
                  ("scale", StandardScaler())]
    steps.append(("model", est))
    return Pipeline(steps)


def build_estimator(name: str, params: dict | None = None):
    p = dict(params or {})
    if name == "logreg":
        return LogisticRegression(C=p.pop("C", 0.5), max_iter=3000, **p)
    if name == "svm_rbf":
        return SVC(C=p.pop("C", 1.0), gamma="scale", probability=True, random_state=S, **p)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, early_stopping=True,
                             max_iter=500, random_state=S, **p)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=p.pop("n_estimators", 600), min_samples_leaf=p.pop("min_samples_leaf", 3),
                                      max_features=p.pop("max_features", "sqrt"), n_jobs=-1, random_state=S, **p)
    if name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=p.pop("n_estimators", 800), min_samples_leaf=p.pop("min_samples_leaf", 2),
                                    max_features=p.pop("max_features", 0.5), n_jobs=-1, random_state=S, **p)
    if name == "hist_gb":
        return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=600, early_stopping=True,
                                              l2_regularization=1.0, random_state=S, **p)
    if name == "xgboost":
        base = dict(n_estimators=700, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.7,
                    min_child_weight=3, reg_lambda=1.0, tree_method="hist", eval_metric="logloss",
                    n_jobs=-1, random_state=S)
        base.update(p)
        return XGBClassifier(**base)
    if name == "lightgbm":
        base = dict(n_estimators=800, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.7, min_child_samples=20, reg_lambda=1.0, n_jobs=-1,
                    random_state=S, verbose=-1)
        base.update(p)
        return LGBMClassifier(**base)
    if name == "catboost":
        base = dict(iterations=1200, learning_rate=0.04, depth=6, l2_leaf_reg=3.0, random_seed=S,
                    verbose=0, thread_count=-1)
        base.update(p)
        return CatBoostClassifier(**base)
    raise KeyError(name)


SCALED = {"logreg", "svm_rbf", "mlp"}
MODEL_NAMES = ["logreg", "svm_rbf", "mlp", "random_forest", "extra_trees", "hist_gb",
               "xgboost", "lightgbm", "catboost"]


def build_pipeline(name: str, params: dict | None = None, **fb_kwargs) -> Pipeline:
    return _pipe(build_estimator(name, params), scale=name in SCALED, **fb_kwargs)
