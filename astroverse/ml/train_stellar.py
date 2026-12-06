"""Train the stellar classifier + Teff/log g/[Fe/H] regressors on MaStar.   python -m astroverse.ml.train_stellar

Classes are Teff-bin labels (a temperature scale, NOT MK spectral types). Targets are MaStar VAC master
parameters, which are themselves model-derived, so the regressors reproduce that pipeline.
Splits are by star (one spectrum per star). The held-out sample stars are excluded from all training.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from astroverse.config import MASTAR_NPZ, STELLAR_METRICS, STELLAR_MODEL
from astroverse.core.physics import CLASS_ORDER, teff_to_class
from astroverse.ml.stellar_features import features, normalise


def build_X(flux: np.ndarray) -> np.ndarray:
    rows = []
    for f in flux.astype(float):
        rows.append(features(*normalise(f)))
    return np.asarray(rows, dtype=np.float32)


def _pipe(model):
    return make_pipeline(PCA(n_components=64, random_state=0), model)


def split(y, seed=0):
    idx = np.arange(len(y))
    try:
        tr, te = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y)
        tr, va = train_test_split(tr, test_size=0.125, random_state=seed, stratify=y[tr])
    except ValueError:  # a class too small to stratify
        tr, te = train_test_split(idx, test_size=0.2, random_state=seed)
        tr, va = train_test_split(tr, test_size=0.125, random_state=seed)
    return tr, va, te


def train(flux, teff, logg, feh, max_iter=300):
    y_cls = teff_to_class(teff).astype(str)
    X = build_X(flux)
    tr, va, te = split(y_cls)
    clf = _pipe(HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.08, class_weight="balanced", random_state=0))
    clf.fit(X[tr], y_cls[tr])
    regs, metrics = {}, {}
    targets = {"log_teff": np.log10(teff), "logg": logg, "feh": feh}
    for k, y in targets.items():
        r = _pipe(HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.08, random_state=0))
        r.fit(X[tr], y[tr])
        regs[k] = r
        pred = r.predict(X[te])
        metrics[f"mae_{k}"] = float(mean_absolute_error(y[te], pred))
        if k == "log_teff":
            metrics["mae_teff_K_median_abs"] = float(np.median(np.abs(10 ** pred - 10 ** y[te])))
            from_reg = teff_to_class(10 ** pred).astype(str)
            metrics["class_agreement_regression_vs_label"] = float(np.mean(from_reg == y_cls[te]))
    pc = clf.predict(X[te])
    metrics.update(
        accuracy=float(accuracy_score(y_cls[te], pc)),
        macro_f1=float(f1_score(y_cls[te], pc, average="macro")),
        majority_baseline_accuracy=float(np.mean(y_cls[te] == max(set(y_cls[tr]), key=list(y_cls[tr]).count))),
        confusion_labels=CLASS_ORDER,
        confusion=confusion_matrix(y_cls[te], pc, labels=CLASS_ORDER).tolist(),
        n_train=int(len(tr)), n_val=int(len(va)), n_test=int(len(te)),
        note="Classes are Teff-bin labels derived from MaStar catalogue temperatures, not MK spectral types.",
    )
    return {"clf": clf, "reg": regs, "classes": list(clf.classes_)}, metrics


def main() -> None:
    z = np.load(MASTAR_NPZ, allow_pickle=True)
    keep = ~z["holdout"] & np.isfinite(z["teff"]) & np.isfinite(z["logg"]) & np.isfinite(z["feh"])
    print(f"Training on {keep.sum():,} stars")
    models, metrics = train(z["flux"][keep], z["teff"][keep], z["logg"][keep], z["feh"][keep])
    STELLAR_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, STELLAR_MODEL, compress=3)
    STELLAR_METRICS.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion"}, indent=2))


if __name__ == "__main__":
    main()
