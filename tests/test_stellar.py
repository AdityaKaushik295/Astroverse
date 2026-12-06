import numpy as np
import pytest

from astroverse.ml import stellar_features as sf
from astroverse.ml.train_stellar import train


def synth_flux(teff, rng):
    """Blackbody continuum + noise. Plumbing test only: NOT a model of real stellar spectra."""
    w = sf.GRID * 1e-10
    f = 1.0 / (w**5 * (np.exp(1.4388e-2 / (w * teff)) - 1))
    f = f / np.median(f[(sf.GRID > 5400) & (sf.GRID < 5600)])
    return f * (1 + 0.01 * rng.standard_normal(f.size))


def test_resample_requires_coverage():
    w = np.linspace(4000, 8000, 500)
    with pytest.raises(ValueError):
        sf.resample(w, np.ones_like(w))


def test_air_to_vacuum():
    assert abs(float(sf.air_to_vacuum(5000.0)) - 5001.395) < 0.01


def test_pipeline_trains_and_recovers_temperature_ordering():
    rng = np.random.default_rng(0)
    teff = rng.uniform(3000, 15000, 400)
    flux = np.stack([synth_flux(t, rng) for t in teff])
    models, metrics = train(flux, teff, np.full(400, 4.4), np.zeros(400), max_iter=60)
    assert metrics["accuracy"] > 0.6
    assert metrics["mae_log_teff"] < 0.08
    assert set(models["classes"]) <= {"M", "K", "G", "F", "A", "OB"}
