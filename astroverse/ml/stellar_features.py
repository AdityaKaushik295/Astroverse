"""Spectrum -> feature conversion shared by training and inference (no model code here)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

WL_MIN, WL_MAX, N_PIX = 3700.0, 9000.0, 2000
GRID = np.geomspace(WL_MIN, WL_MAX, N_PIX)  # log-spaced, angstrom, vacuum
N_SHAPE = 32
CONT_WINDOW = 151  # pixels (~400 A)

# Rest wavelengths in AIR (angstrom); converted to vacuum below because MaStar is in vacuum.
_LINES_AIR = {
    "Ca II K": 3933.66, "Ca II H": 3968.47, "H delta": 4101.74, "H gamma": 4340.47, "He I": 4471.48,
    "H beta": 4861.35, "Mg b": 5175.0, "Na D": 5892.9, "H alpha": 6562.80, "Ca II triplet": 8542.09,
}


def air_to_vacuum(wl_air):
    """IAU standard air-to-vacuum conversion (Morton 2000)."""
    w = np.asarray(wl_air, dtype=float)
    return w * (1.0 + 2.735182e-4 + 131.4182 / w**2 + 2.76249e8 / w**4)


LINES = {k: float(air_to_vacuum(v)) for k, v in _LINES_AIR.items()}


def resample(wave, flux):
    """Interpolate an arbitrary (vacuum) spectrum onto GRID. Raises if coverage is insufficient."""
    wave = np.asarray(wave, dtype=float)
    flux = np.asarray(flux, dtype=float)
    ok = np.isfinite(wave) & np.isfinite(flux)
    wave, flux = wave[ok], flux[ok]
    if wave.size < 50:
        raise ValueError("spectrum has too few valid points")
    order = np.argsort(wave)
    wave, flux = wave[order], flux[order]
    if wave[0] > WL_MIN or wave[-1] < WL_MAX:
        raise ValueError(f"spectrum must cover {WL_MIN:.0f}-{WL_MAX:.0f} A (vacuum); got {wave[0]:.0f}-{wave[-1]:.0f} A")
    return np.interp(GRID, wave, flux)


def normalise(flux_grid):
    """Return (continuum-normalised flux, colour-shape vector)."""
    f = np.asarray(flux_grid, dtype=float)
    ref = np.median(f[(GRID > 5400) & (GRID < 5600)])
    if not np.isfinite(ref) or ref <= 0:
        raise ValueError("spectrum has non-positive flux near 5500 A")
    f = f / ref
    cont = median_filter(f, size=CONT_WINDOW, mode="nearest")
    cont = np.where(cont > 1e-6, cont, 1e-6)
    norm = f / cont
    edges = np.linspace(0, N_PIX, N_SHAPE + 1).astype(int)
    shape = np.array([np.log10(max(np.median(f[a:b]), 1e-4)) for a, b in zip(edges[:-1], edges[1:])])
    return norm, shape


def features(norm, shape):
    return np.concatenate([np.asarray(norm)[::4], np.asarray(shape)])


def line_depths(norm_flux, flux_grid):
    """Relative depth of notable lines: 1 - centre / local continuum (positive = absorption)."""
    out = []
    f = np.asarray(flux_grid, dtype=float)
    for name, w0 in LINES.items():
        c = (GRID > w0 - 4) & (GRID < w0 + 4)
        side = ((GRID > w0 - 30) & (GRID < w0 - 14)) | ((GRID > w0 + 14) & (GRID < w0 + 30))
        if c.sum() < 2 or side.sum() < 4:
            continue
        cont = np.median(f[side])
        if cont <= 0:
            continue
        out.append({"line": name, "wavelength_A": round(w0, 2), "depth": round(float(1 - np.mean(f[c]) / cont), 3)})
    return out
