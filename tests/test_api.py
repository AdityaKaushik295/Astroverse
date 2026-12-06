import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from astroverse import config as C
from astroverse.data.fetch_gaia import process
from astroverse.data.fetch_mist import build_grid
from astroverse.ml import stellar_features as sf
from astroverse.ml.train_stellar import train
from tests.test_evolution import fake_track
from tests.test_stellar import synth_flux


def fake_gaia(n=4000, seed=1):
    """Random numbers shaped like the Gaia query result. Plumbing test only."""
    r = np.random.default_rng(seed)
    c = r.uniform(-0.2, 3.0, n)
    return pd.DataFrame({
        "source_id": r.integers(1, 2**62, n), "ra": r.uniform(0, 360, n), "dec": r.uniform(-90, 90, n),
        "parallax": r.uniform(10.5, 100, n), "parallax_error": 0.05, "phot_g_mean_mag": r.uniform(6, 18, n),
        "phot_bp_mean_mag": 10.0, "phot_rp_mean_mag": 9.0, "bp_rp": c, "ruwe": 1.0,
        "phot_bp_rp_excess_factor": 1.2 + 0.03 * c**2, "nu_eff_used_in_astrometry": 1.5, "pseudocolour": np.nan,
        "ecl_lat": 10.0, "astrometric_params_solved": 31,
        "teff_gspphot": np.where(r.random(n) < 0.7, r.uniform(3000, 9000, n), np.nan), "logg_gspphot": 4.5,
        "mh_gspphot": 0.0, "ag_gspphot": 0.0, "lum_flame": np.where(r.random(n) < 0.5, 10 ** r.uniform(-3, 1, n), np.nan),
        "radius_flame": 1.0, "spectraltype_esphs": None,
    })


@pytest.fixture()
def client(tmp_path, monkeypatch):
    df = process(fake_gaia(), zero_point=lambda d: np.zeros(len(d)))
    df.to_parquet(tmp_path / "g.parquet")
    tr = {f: {m: fake_track(m) for m in [0.5, 1.0, 2.0, 10.0]} for f in [-1.0, 0.0]}
    np.savez(tmp_path / "m.npz", **build_grid(tr))
    rng = np.random.default_rng(0)
    teff = rng.uniform(3000, 15000, 300)
    flux = np.stack([synth_flux(t, rng) for t in teff])
    models, metrics = train(flux, teff, np.full(300, 4.4), np.zeros(300), max_iter=40)
    import joblib
    joblib.dump(models, tmp_path / "s.joblib")
    (tmp_path / "samples.json").write_text(json.dumps([{"id": "T-1", "teff_cat": float(teff[0]), "logg_cat": 4.4, "feh_cat": 0.0,
                                                         "teff_class_cat": "K", "flux": flux[0].tolist(), "gaia": None}]))
    for name, p in [("GAIA_HRD", "g.parquet"), ("MIST_GRID", "m.npz"), ("STELLAR_MODEL", "s.joblib"),
                    ("MASTAR_SAMPLES", "samples.json"), ("STELLAR_METRICS", "none.json"), ("GALAXY_MODEL", "none.pt")]:
        monkeypatch.setattr(C, name, tmp_path / p)
    from astroverse.api.app import app

    with TestClient(app) as c:
        yield c, df, flux


def test_health_reports_missing_galaxy(client):
    c, *_ = client
    h = c.get("/api/health").json()
    assert h["hrd"] and h["evolution"] and h["stellar"] and not h["galaxy"]
    assert c.get("/api/galaxy/samples").status_code == 503


def test_hrd_points_viewport_and_subsample(client):
    c, df, _ = client
    r = c.get("/api/hrd/points", params={"mode": "obs", "x0": 0, "x1": 1, "y0": 0, "y1": 20, "max_points": 100}).json()
    assert r["n_returned"] <= 140 and r["subsampled"] and r["n_in_view"] > 100
    assert all(0 <= v <= 1 for v in r["x"])
    t = c.get("/api/hrd/points", params={"mode": "theory", "x0": -5, "x1": 5, "y0": -9, "y1": 9}).json()
    assert 0 < t["n_returned"] < len(df)  # only stars with Teff and L


def test_hrd_filters_and_star_detail(client):
    c, df, _ = client
    r = c.get("/api/hrd/points", params={"regions": "white_dwarf"}).json()
    assert set(r["region"]) <= {2}
    sid = df["source_id"].iloc[0]
    s = c.get(f"/api/hrd/star/{sid}").json()
    assert set(s) == {"source_id", "OBS", "CALC", "CAT"} and s["CALC"]["distance_pc"] > 0
    assert c.get("/api/hrd/star/1").status_code == 404
    assert "Gaia" in c.get("/api/hrd/meta").json()["acknowledgement"]


def test_evolution_endpoint(client):
    c, *_ = client
    t = c.get("/api/evolution/track", params={"mass": 1.5, "feh": 0}).json()
    assert t["fate"]["simulated"] is False and len(t["log_age"]) > 100
    assert c.get("/api/evolution/track", params={"mass": 500}).status_code == 422


def test_stellar_endpoints(client):
    c, _, flux = client
    r = c.get("/api/stellar/sample/T-1").json()
    assert set(r["PRED"]["class_probabilities"]) <= {"M", "K", "G", "F", "A", "OB"} and r["CAT"]["teff_class"] == "K"
    csv = "\n".join(f"{w:.3f},{f:.6f}" for w, f in zip(sf.GRID, flux[1])).encode()
    up = c.post("/api/stellar/classify", files={"file": ("s.csv", csv)}).json()
    assert up["PRED"]["teff_K"] > 2000
    bad = c.post("/api/stellar/classify", files={"file": ("s.csv", b"1,2\n3,4\n")})
    assert bad.status_code == 422
