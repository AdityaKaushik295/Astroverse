"""Shared astrophysics helpers and provenance definitions.

Provenance tags used everywhere (API + UI):
  OBS    measured directly (fluxes, magnitudes, parallax)
  CAT    taken from a catalogue but derived from models (e.g. Gaia GSP-Phot Teff, MaStar parameters)
  CALC   computed by AstroVerse from other quantities with a textbook formula
  PRED   output of an AstroVerse machine-learning model
  MODEL  theoretical stellar-evolution model output (MIST)
"""
from __future__ import annotations

import numpy as np

PROVENANCE = {
    "OBS": "Measured directly by the instrument or survey.",
    "CAT": "Catalogue value. Often model-derived (e.g. fitted to spectra or photometry), not a direct measurement.",
    "CALC": "Computed by AstroVerse from other quantities using a standard formula.",
    "PRED": "Predicted by an AstroVerse machine-learning model; not an independent measurement.",
    "MODEL": "Output of a theoretical stellar-evolution model (MIST).",
}

T_SUN = 5772.0  # K, IAU 2015 nominal solar effective temperature

# Conventional approximate Teff boundaries for the Harvard classes (K). These are
# a temperature scale, NOT genuine MK spectral classifications. O and B are merged
# because the MaStar sample contains almost no O stars.
TEFF_CLASS_BOUNDS = [
    ("M", 0.0, 3700.0),
    ("K", 3700.0, 5200.0),
    ("G", 5200.0, 6000.0),
    ("F", 6000.0, 7500.0),
    ("A", 7500.0, 10000.0),
    ("OB", 10000.0, 1e9),
]
CLASS_ORDER = [c for c, _, _ in TEFF_CLASS_BOUNDS]

CLASS_INFO = {
    "OB": ("above 10,000 K", "Blue-white", "Strong Balmer lines (B/A), He I lines in hot B stars, weak metals."),
    "A": ("7,500 - 10,000 K", "White", "Balmer lines at their strongest; weak Ca II K."),
    "F": ("6,000 - 7,500 K", "Yellow-white", "Weakening Balmer lines; Ca II H and K growing."),
    "G": ("5,200 - 6,000 K", "Yellow", "Strong Ca II H and K; Na D and Mg b lines; Sun-like."),
    "K": ("3,700 - 5,200 K", "Orange", "Strong metal lines and the G band; molecular bands begin."),
    "M": ("below 3,700 K", "Red", "Strong TiO molecular bands dominate the optical spectrum."),
}

REGION_NAMES = {0: "main_sequence", 1: "giant", 2: "white_dwarf", 3: "supergiant"}
REGION_LABELS = {
    "main_sequence": "Main sequence (incl. subgiants and unresolved binaries)",
    "giant": "Red giants",
    "white_dwarf": "White dwarfs",
    "supergiant": "Supergiants",
}


def teff_to_class(teff):
    """Map effective temperature (K) to an approximate Harvard class label. NaN -> ''."""
    t = np.atleast_1d(np.asarray(teff, dtype=float))
    out = np.full(t.shape, "", dtype=object)
    for name, lo, hi in TEFF_CLASS_BOUNDS:
        out[(t >= lo) & (t < hi)] = name
    return out


def distance_pc(parallax_mas):
    """d = 1000 / p, with p in milliarcseconds. Only reliable for precise parallaxes."""
    return 1000.0 / np.asarray(parallax_mas, dtype=float)


def absolute_mag(apparent_mag, parallax_mas, extinction=0.0):
    """M = m - 5 log10(d) + 5 - A, with d = 1000/p pc. Equivalent to m + 5 log10(p) - 10 - A."""
    p = np.asarray(parallax_mas, dtype=float)
    return np.asarray(apparent_mag, dtype=float) + 5.0 * np.log10(p) - 10.0 - extinction


def radius_rsun(lum_lsun, teff_k):
    """Stefan-Boltzmann: L = 4 pi R^2 sigma T^4  ->  R/Rsun = sqrt(L/Lsun) / (T/Tsun)^2."""
    return np.sqrt(np.asarray(lum_lsun, dtype=float)) / (np.asarray(teff_k, dtype=float) / T_SUN) ** 2


def hrd_region(bp_rp, mg):
    """Heuristic HR-diagram region codes in (BP-RP, M_G). Returns ints (see REGION_NAMES).

    These are simple visual guides, NOT a formal classification: the white-dwarf cut
    uses the common linear form M_G > 5 (BP-RP) + 6; giants are luminous red stars
    well above the main sequence; the main-sequence class also contains subgiants and
    unresolved binaries. Supergiants are essentially absent from a 100 pc volume.
    """
    c = np.asarray(bp_rp, dtype=float)
    m = np.asarray(mg, dtype=float)
    region = np.zeros(c.shape, dtype=np.int8)
    region[(c > 0.8) & (m < 3.5)] = 1
    region[(m > 5.0 * c + 6.0) & (m > 5.0)] = 2
    region[m < -3.0] = 3
    return region
