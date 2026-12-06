"""Stellar spectrum inference service."""
from __future__ import annotations

import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from astroverse.core.physics import CLASS_INFO, teff_to_class
from astroverse.ml.stellar_features import GRID, features, line_depths, normalise, resample


class StellarService:
    def __init__(self, model_path: Path, samples_path: Path | None, metrics_path: Path | None):
        self.models = joblib.load(model_path)
        self.samples = json.loads(samples_path.read_text()) if samples_path and samples_path.exists() else []
        self.metrics = json.loads(metrics_path.read_text()) if metrics_path and metrics_path.exists() else {}
        self._by_id = {s["id"]: s for s in self.samples}

    def list_samples(self) -> list:
        return [{"id": s["id"], "teff_class_cat": s["teff_class_cat"], "teff_cat": s["teff_cat"]} for s in self.samples]

    def predict_grid(self, flux_grid) -> dict:
        norm, shape = normalise(flux_grid)
        X = features(norm, shape)[None, :]
        proba = self.models["clf"].predict_proba(X)[0]
        classes = self.models["classes"]
        top = classes[int(np.argmax(proba))]
        teff = float(10 ** self.models["reg"]["log_teff"].predict(X)[0])
        logg = float(self.models["reg"]["logg"].predict(X)[0])
        feh = float(self.models["reg"]["feh"].predict(X)[0])
        rng, color, feats = CLASS_INFO[top]
        return {
            "wavelength_A": np.round(GRID, 2).tolist(),
            "flux": np.round(np.asarray(flux_grid, float) / np.median(np.asarray(flux_grid)[(GRID > 5400) & (GRID < 5600)]), 4).tolist(),
            "flux_normalised": np.round(norm, 4).tolist(),
            "lines": line_depths(norm, np.asarray(flux_grid, float)),
            "PRED": {
                "class": top,
                "class_probabilities": {c: round(float(p), 4) for c, p in zip(classes, proba)},
                "teff_K": round(teff, 0), "logg": round(logg, 2), "feh": round(feh, 2),
                "class_from_predicted_teff": str(teff_to_class(teff)[0]),
                "typical_error": {k: v for k, v in self.metrics.items() if k.startswith("mae_")},
            },
            "class_info": {"teff_range": rng, "colour": color, "features": feats},
            "caveat": "Teff-bin classes approximate the Harvard sequence; they are not genuine MK spectral classifications.",
        }

    def predict_sample(self, sid: str) -> dict | None:
        s = self._by_id.get(sid)
        if not s:
            return None
        out = self.predict_grid(np.asarray(s["flux"], float))
        out["id"] = sid
        out["CAT"] = {"teff_K": s["teff_cat"], "logg": s["logg_cat"], "feh": s["feh_cat"], "teff_class": s["teff_class_cat"],
                      "source": "MaStar DR17 stellar-parameter VAC (master set)"}
        out["gaia"] = s.get("gaia")
        return out

    def predict_upload(self, content: bytes) -> dict:
        try:
            df = pd.read_csv(io.BytesIO(content), sep=None, engine="python", comment="#", header=None)
            wave, flux = pd.to_numeric(df.iloc[:, 0], errors="coerce"), pd.to_numeric(df.iloc[:, 1], errors="coerce")
        except Exception as e:
            raise ValueError(f"could not read a two-column (wavelength, flux) text file: {e}")
        grid = resample(wave.to_numpy(), flux.to_numpy())
        out = self.predict_grid(grid)
        out["id"] = "upload"
        return out
