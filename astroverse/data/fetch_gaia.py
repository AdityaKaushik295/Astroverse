"""Download the Gaia DR3 local-volume sample and build data/processed/gaia_hrd.parquet.

    python -m astroverse.data.fetch_gaia

Cuts: parallax > 10 mas (d < ~100 pc), parallax_over_error > 10, RUWE < 1.4 and the
BP/RP excess-factor cut. Parallaxes are corrected with the Lindegren et al. (2021)
zero point (gaiadr3-zeropoint package).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from astroverse.config import GAIA_HRD, PROC
from astroverse.core.physics import absolute_mag, distance_pc, hrd_region, teff_to_class

QUERY = """
SELECT g.source_id, g.ra, g.dec, g.parallax, g.parallax_error, g.phot_g_mean_mag,
       g.phot_bp_mean_mag, g.phot_rp_mean_mag, g.bp_rp, g.ruwe, g.phot_bp_rp_excess_factor,
       g.nu_eff_used_in_astrometry, g.pseudocolour, g.ecl_lat, g.astrometric_params_solved,
       ap.teff_gspphot, ap.logg_gspphot, ap.mh_gspphot, ap.ag_gspphot,
       ap.lum_flame, ap.radius_flame, ap.spectraltype_esphs
FROM gaiadr3.gaia_source AS g
LEFT JOIN gaiadr3.astrophysical_parameters AS ap ON ap.source_id = g.source_id
WHERE g.parallax > 10 AND g.parallax_over_error > 10 AND g.ruwe < 1.4
  AND g.phot_g_mean_mag IS NOT NULL AND g.bp_rp IS NOT NULL
"""


def parallax_zero_point(df: pd.DataFrame) -> np.ndarray:
    """Lindegren+2021 zero point in mas (NaN outside its validity range)."""
    from zero_point import zpt

    zpt.load_tables()
    return np.asarray(
        zpt.get_zpt(
            df["phot_g_mean_mag"].to_numpy(float),
            df["nu_eff_used_in_astrometry"].to_numpy(float),
            df["pseudocolour"].to_numpy(float),
            df["ecl_lat"].to_numpy(float),
            df["astrometric_params_solved"].to_numpy(int),
            _warnings=False,
        )
    )


def process(df: pd.DataFrame, zero_point=parallax_zero_point) -> pd.DataFrame:
    """Quality cuts, zero-point correction and derived columns (pure function, unit-testable)."""
    df = df.copy()
    bp_rp = df["bp_rp"].to_numpy(float)
    exc = df["phot_bp_rp_excess_factor"].to_numpy(float)
    ok = (exc > 1.0 + 0.015 * bp_rp**2) & (exc < 1.3 + 0.06 * bp_rp**2)
    df = df[ok].copy()

    df["parallax_zp"] = zero_point(df)
    df["parallax_corr"] = df["parallax"] - df["parallax_zp"]
    df = df[np.isfinite(df["parallax_corr"])]
    df = df[df["parallax_corr"] / df["parallax_error"] > 10].copy()

    df["dist_pc"] = distance_pc(df["parallax_corr"])
    df["mg"] = absolute_mag(df["phot_g_mean_mag"], df["parallax_corr"])
    df["region"] = hrd_region(df["bp_rp"], df["mg"])
    df["teff_class"] = teff_to_class(df["teff_gspphot"].to_numpy(float))
    df.loc[df["teff_gspphot"].isna(), "teff_class"] = ""
    df["log_teff"] = np.log10(df["teff_gspphot"])
    df["log_lum"] = np.log10(df["lum_flame"])
    df["rand"] = np.random.default_rng(42).random(len(df)).astype("float32")
    df["spectraltype_esphs"] = df["spectraltype_esphs"].fillna("").astype(str)
    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype("float32")
    return df.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=0, help="limit rows (testing only)")
    ap.add_argument("--print-query", action="store_true")
    args = ap.parse_args()
    q = QUERY if not args.top else QUERY.replace("SELECT", f"SELECT TOP {args.top}", 1)
    if args.print_query:
        print(q)
        return
    from astroquery.gaia import Gaia

    Gaia.ROW_LIMIT = -1
    print("Submitting asynchronous ADQL job to the Gaia archive (a few minutes)...")
    job = Gaia.launch_job_async(q, dump_to_file=False)
    raw = job.get_results().to_pandas()
    print(f"Downloaded {len(raw):,} rows")
    out = process(raw)
    PROC.mkdir(parents=True, exist_ok=True)
    out.to_parquet(GAIA_HRD, index=False)
    print(f"Wrote {GAIA_HRD} with {len(out):,} stars after quality cuts")


if __name__ == "__main__":
    main()
