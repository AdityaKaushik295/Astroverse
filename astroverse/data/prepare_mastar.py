"""Build data/processed/mastar.npz and mastar_samples.json from the MaStar DR17 files.

Download first (about 5 GB for the spectra; use a browser, wget or rsync):
  https://data.sdss.org/sas/dr17/manga/spectro/mastar/v3_1_1/v1_7_7/mastar-goodspec-v3_1_1-v1_7_7.fits.gz
  https://data.sdss.org/sas/dr17/manga/spectro/mastar/v3_1_1/v1_7_7/vac/parameters/   (per-star params file, v2)
Put both in data/raw/mastar/ and run:

    python -m astroverse.data.prepare_mastar            # add --no-gaia to skip the Gaia crossmatch

One spectrum (highest S/N visit) is kept per star, resampled to a fixed log-wavelength grid.
Labels: Teff, log g, [Fe/H] from the MaStar parameter VAC "master" (median) set (TEFF_MED etc.) = CAT values.
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
from pathlib import Path

import numpy as np

from astroverse.config import MASTAR_NPZ, MASTAR_SAMPLES, PROC, RAW
from astroverse.core.physics import CLASS_ORDER, teff_to_class
from astroverse.ml.stellar_features import GRID, resample

N_SAMPLES_PER_CLASS = 6


def _col(names, *cands):
    low = {n.upper(): n for n in names}
    for c in cands:
        if c.upper() in low:
            return low[c.upper()]
    return None


def snr_per_row(flux, ivar):
    if ivar is not None:
        return np.nanmedian(flux * np.sqrt(np.clip(ivar, 0, None)), axis=1)
    d = np.diff(flux, axis=1)
    return np.nanmedian(flux, axis=1) / (np.nanstd(d, axis=1) / np.sqrt(2) + 1e-9)


def gunzip(src: Path) -> Path:
    dst = src.with_suffix("")
    if not dst.exists():
        print(f"Decompressing {src.name} (needs ~free disk space of several GB)...")
        with gzip.open(src, "rb") as fi, open(dst, "wb") as fo:
            shutil.copyfileobj(fi, fo, 1 << 24)
    return dst


def gaia_crossmatch(ra: float, dec: float):
    """Nearest Gaia DR3 source within 3 arcsec -> dict with CALC absolute magnitude when parallax is precise."""
    import pandas as pd
    from astroquery.gaia import Gaia

    from astroverse.core.physics import absolute_mag
    from astroverse.data.fetch_gaia import parallax_zero_point

    q = f"""SELECT TOP 1 source_id, ra, dec, parallax, parallax_error, phot_g_mean_mag, bp_rp, nu_eff_used_in_astrometry,
            pseudocolour, ecl_lat, astrometric_params_solved, DISTANCE(POINT(ra,dec), POINT({ra},{dec})) AS sep
            FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra},{dec},{3/3600}))
            ORDER BY sep"""
    r = Gaia.launch_job(q).get_results().to_pandas()
    if r.empty:
        return None
    row = r.iloc[0]
    zp = float(parallax_zero_point(pd.DataFrame([row]))[0])
    plx = float(row.parallax) - (zp if np.isfinite(zp) else 0.0)
    good = plx / float(row.parallax_error) > 10
    return {
        "source_id": str(int(row.source_id)), "separation_arcsec": round(float(row.sep) * 3600, 2),
        "G_mag": round(float(row.phot_g_mean_mag), 3), "BP_RP": None if np.isnan(row.bp_rp) else round(float(row.bp_rp), 3),
        "parallax_corrected_mas": round(plx, 3), "parallax_over_error_ok": bool(good),
        "abs_mag_G": round(float(absolute_mag(row.phot_g_mean_mag, plx)), 3) if good and plx > 0 else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goodspec", default=str(RAW / "mastar" / "mastar-goodspec-v3_1_1-v1_7_7.fits.gz"))
    ap.add_argument("--params", default=str(RAW / "mastar" / "mastar-goodstars-v3_1_1-v1_7_7-params-v2.fits"))
    ap.add_argument("--no-gaia", action="store_true")
    ap.add_argument("--chunk", type=int, default=1000)
    args = ap.parse_args()
    from astropy.io import fits

    spec_path = Path(args.goodspec)
    if spec_path.suffix == ".gz":
        spec_path = gunzip(spec_path)

    with fits.open(args.params, memmap=True) as h:
        p = h[1].data
        pn = p.names
        pid = np.char.strip(np.asarray(p[_col(pn, "MANGAID")]).astype(str))
        ok = np.asarray(p[_col(pn, "NGROUPS")]) >= 1
        par = {pid[i]: (float(p[_col(pn, "TEFF_MED")][i]), float(p[_col(pn, "LOGG_MED")][i]), float(p[_col(pn, "FEH_MED")][i]))
               for i in np.where(ok)[0]}
        pra, pdec = _col(pn, "RA", "OBJRA"), _col(pn, "DEC", "OBJDEC")
        coords = {pid[i]: (float(p[pra][i]), float(p[pdec][i])) for i in np.where(ok)[0]} if pra and pdec else {}
    print(f"{len(par):,} stars with valid parameters")

    best: dict = {}
    with fits.open(spec_path, memmap=True) as h:
        d = h[1].data
        names = d.names
        c_id, c_w, c_f, c_iv = _col(names, "MANGAID"), _col(names, "WAVE"), _col(names, "FLUX"), _col(names, "IVAR")
        if not (c_id and c_w and c_f):
            raise SystemExit(f"Unexpected goodspec columns: {names}")
        n = len(d)
        for a in range(0, n, args.chunk):
            sl = d[a : a + args.chunk]
            ids = np.char.strip(np.asarray(sl[c_id]).astype(str))
            flux = np.asarray(sl[c_f], dtype=np.float64)
            ivar = np.asarray(sl[c_iv], dtype=np.float64) if c_iv else None
            wave = np.asarray(sl[c_w], dtype=np.float64)
            snr = snr_per_row(flux, ivar)
            for i, mid in enumerate(ids):
                if mid not in par or not np.isfinite(snr[i]) or (mid in best and best[mid][0] >= snr[i]):
                    continue
                f = flux[i].copy()
                f[~np.isfinite(f) | (f <= 0)] = np.nan
                if ivar is not None:
                    f[ivar[i] <= 0] = np.nan
                try:
                    g = resample(wave[i], f)
                except ValueError:
                    continue
                best[mid] = (float(snr[i]), (g / np.median(g[(GRID > 5400) & (GRID < 5600)])).astype(np.float16))
            print(f"  processed {min(a + args.chunk, n):,}/{n:,} visits; {len(best):,} stars kept", end="\r")
    print()
    ids = sorted(best)
    teff = np.array([par[i][0] for i in ids]); logg = np.array([par[i][1] for i in ids]); feh = np.array([par[i][2] for i in ids])
    cls = teff_to_class(teff)
    snr = np.array([best[i][0] for i in ids])
    flux = np.stack([best[i][1] for i in ids])

    holdout = np.zeros(len(ids), dtype=bool)
    for c in CLASS_ORDER:
        idx = np.where((cls == c) & np.isfinite(teff))[0]
        holdout[idx[np.argsort(-snr[idx])][:N_SAMPLES_PER_CLASS]] = True
    PROC.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MASTAR_NPZ, mangaid=np.array(ids), flux=flux, teff=teff, logg=logg, feh=feh, snr=snr, holdout=holdout)
    print(f"Wrote {MASTAR_NPZ}: {len(ids):,} stars; class counts:", {c: int((cls == c).sum()) for c in CLASS_ORDER})

    samples = []
    for i in np.where(holdout)[0]:
        xm = None
        if not args.no_gaia and ids[i] in coords:
            try:
                xm = gaia_crossmatch(*coords[ids[i]])
            except Exception as e:  # network/archive problems must not kill the pipeline
                print(f"  Gaia crossmatch failed for {ids[i]}: {e}")
        samples.append({"id": ids[i], "teff_cat": round(float(teff[i]), 1), "logg_cat": round(float(logg[i]), 3),
                        "feh_cat": round(float(feh[i]), 3), "snr": round(float(snr[i]), 1), "teff_class_cat": str(cls[i]),
                        "flux": np.round(flux[i].astype(float), 4).tolist(), "gaia": xm})
    MASTAR_SAMPLES.write_text(json.dumps(samples))
    print(f"Wrote {MASTAR_SAMPLES} ({len(samples)} held-out sample stars)")


if __name__ == "__main__":
    main()
