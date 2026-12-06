"""Gaia HR-diagram data service (in-memory pandas)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from astroverse.config import GAIA_ACK
from astroverse.core.physics import CLASS_ORDER, REGION_LABELS, REGION_NAMES

MODES = {"obs": ("bp_rp", "mg"), "theory": ("log_teff", "log_lum")}


class HRDService:
    def __init__(self, path: Path):
        self.df = pd.read_parquet(path)
        self.df["source_id"] = self.df["source_id"].astype("int64")
        self._by_id = self.df.set_index("source_id", drop=False)

    def meta(self) -> dict:
        d = self.df
        stats = {}
        for code, name in REGION_NAMES.items():
            s = d[d["region"] == code]
            stats[name] = {
                "label": REGION_LABELS[name],
                "count": int(len(s)),
                "median_mg": None if s.empty else float(s["mg"].median()),
                "median_bp_rp": None if s.empty else float(s["bp_rp"].median()),
            }
        cls = {c: int((d["teff_class"] == c).sum()) for c in CLASS_ORDER}
        return {
            "n_stars": int(len(d)),
            "n_with_teff": int(d["teff_gspphot"].notna().sum()),
            "n_with_lum": int(d["lum_flame"].notna().sum()),
            "region_stats": stats,
            "teff_class_counts": cls,
            "acknowledgement": GAIA_ACK,
            "selection": "Gaia DR3, parallax > 10 mas (d < ~100 pc), parallax/error > 10, RUWE < 1.4, BP/RP excess-factor cut, "
                         "Lindegren+2021 parallax zero-point. Extinction not corrected (negligible at this distance, but not zero).",
        }

    def points(self, mode, x0, x1, y0, y1, max_points, regions, classes) -> dict:
        xc, yc = MODES[mode]
        d = self.df
        m = (d[xc] >= x0) & (d[xc] <= x1) & (d[yc] >= y0) & (d[yc] <= y1)
        if regions:
            codes = [k for k, v in REGION_NAMES.items() if v in regions]
            m &= d["region"].isin(codes)
        if classes:
            m &= d["teff_class"].isin(classes)
        n_view = int(m.sum())
        if n_view > max_points:
            m &= d["rand"] < (max_points / n_view)
        s = d[m]
        teff = s["teff_gspphot"]
        return {
            "n_in_view": n_view,
            "n_returned": int(len(s)),
            "subsampled": n_view > len(s),
            "id": s["source_id"].astype(str).tolist(),
            "x": s[xc].round(4).tolist(),
            "y": s[yc].round(4).tolist(),
            "bp_rp": s["bp_rp"].round(3).tolist(),
            "mg": s["mg"].round(3).tolist(),
            "teff": [None if np.isnan(v) else int(v) for v in teff],
            "region": s["region"].astype(int).tolist(),
        }

    def star(self, source_id: int) -> dict | None:
        if source_id not in self._by_id.index:
            return None
        r = self._by_id.loc[source_id]

        def f(v, nd=4):
            return None if pd.isna(v) else round(float(v), nd)

        return {
            "source_id": str(source_id),
            "OBS": {"ra_deg": f(r.ra, 6), "dec_deg": f(r.dec, 6), "G_mag": f(r.phot_g_mean_mag),
                    "BP_mag": f(r.phot_bp_mean_mag), "RP_mag": f(r.phot_rp_mean_mag), "BP_RP": f(r.bp_rp),
                    "parallax_mas": f(r.parallax), "parallax_error_mas": f(r.parallax_error)},
            "CALC": {"parallax_zero_point_mas": f(r.parallax_zp), "parallax_corrected_mas": f(r.parallax_corr),
                     "distance_pc": f(r.dist_pc, 3), "abs_mag_G": f(r.mg, 3),
                     "region": REGION_NAMES[int(r.region)], "teff_class_from_gspphot": r.teff_class or None},
            "CAT": {"teff_gspphot_K": f(r.teff_gspphot, 0), "logg_gspphot": f(r.logg_gspphot, 3),
                    "mh_gspphot": f(r.mh_gspphot, 3), "luminosity_flame_Lsun": f(r.lum_flame, 4),
                    "radius_flame_Rsun": f(r.radius_flame, 4), "spectral_type_esphs": r.spectraltype_esphs or None},
        }
