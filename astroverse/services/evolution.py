"""Stellar evolution tracks: interpolation of precomputed MIST EEP tracks.

All track quantities are MODEL output. Mass interpolation is linear in log(mass) at fixed
EEP (equivalent evolutionary point), the same idea MIST uses to build isochrones.
Metallicity is NOT interpolated: requests snap to the nearest tabulated [Fe/H].
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from astroverse.core.physics import T_SUN, radius_rsun

# MIST/FSPS phase codes (documented in read_mist_models.py)
PHASE_NAMES = {
    -1: "Pre-main sequence",
    0: "Main sequence",
    2: "Subgiant / red giant branch",
    3: "Core helium burning",
    4: "Early AGB",
    5: "Thermally pulsing AGB",
    6: "Post-AGB",
    9: "Wolf-Rayet",
}
COL = {"log_age": 0, "log_L": 1, "log_Teff": 2, "log_R": 3, "log_g": 4, "mass": 5, "phase": 6}


def fate_annotation(mass: float) -> dict:
    """Educational annotation of the expected end state. NOT simulated: MIST tracks stop earlier."""
    if mass < 0.5:
        title = "Long-lived red dwarf"
        text = (
            "Main-sequence lifetimes of such low-mass stars far exceed the age of the Universe, so none "
            "has finished evolving. Theory expects an eventual helium-core white dwarf."
        )
    elif mass < 8.0:
        title = "Red giant, asymptotic giant branch, planetary nebula, white dwarf"
        text = (
            "The star swells into a red giant, later ejects its envelope as a planetary nebula and leaves "
            "a carbon-oxygen white dwarf. The nebula phase lasts only about 10^4 yr and is not modelled "
            "as a separate event in MIST."
        )
    elif mass < 20.0:
        title = "Red supergiant, core-collapse supernova, neutron star"
        text = (
            "The core exhausts nuclear fuel and collapses, producing a supernova and, typically, a neutron "
            "star. MIST tracks end near central carbon depletion, before the explosion."
        )
    else:
        title = "Massive star, supernova or direct collapse, black hole possible"
        text = (
            "Very massive stars may leave black holes, by fallback or direct collapse. The outcome depends "
            "strongly on mass loss, metallicity, rotation and binarity. MIST tracks end before the final collapse."
        )
    return {
        "title": title,
        "text": text,
        "simulated": False,
        "note": (
            "Annotation based on approximate literature mass thresholds (about 0.5, 8 and 20 solar masses); "
            "real boundaries are uncertain and depend on physics beyond this model."
        ),
    }


class EvolutionGrid:
    def __init__(self, path: Path):
        z = np.load(path)
        self.feh = z["feh"].astype(float)
        self.mass = z["mass"].astype(float)
        self.grid = z["grid"]  # (n_feh, n_mass, n_eep, 7)
        self.n_eep = z["n_eep"]

    def meta(self) -> dict:
        return {
            "feh": self.feh.tolist(),
            "mass_min": float(self.mass[0]),
            "mass_max": float(self.mass[-1]),
            "n_tracks": int(len(self.mass)),
            "phase_names": {str(k): v for k, v in PHASE_NAMES.items()},
            "source": "MIST v1.2 (Choi et al. 2016; Dotter 2016; Paxton et al. 2011, 2013, 2015), v/vcrit=0.4",
        }

    def nearest_feh(self, feh: float) -> int:
        return int(np.argmin(np.abs(self.feh - feh)))

    def track(self, mass: float, feh: float) -> dict:
        if not (self.mass[0] <= mass <= self.mass[-1]):
            raise ValueError(f"mass must be between {self.mass[0]:g} and {self.mass[-1]:g} solar masses")
        fi = self.nearest_feh(feh)
        lm = np.log10(self.mass)
        j = int(np.clip(np.searchsorted(lm, np.log10(mass)) - 1, 0, len(lm) - 2))
        w = float((np.log10(mass) - lm[j]) / (lm[j + 1] - lm[j]))
        n = int(min(self.n_eep[fi, j], self.n_eep[fi, j + 1]))
        lo, hi = self.grid[fi, j, :n].astype(float), self.grid[fi, j + 1, :n].astype(float)
        out = (1 - w) * lo + w * hi
        out[:, COL["phase"]] = (lo if w < 0.5 else hi)[:, COL["phase"]]
        ok = np.isfinite(out).all(axis=1)
        out = out[ok]
        age = out[:, COL["log_age"]]
        order = np.maximum.accumulate(age)  # guard against tiny non-monotonic interpolation artefacts
        out[:, COL["log_age"]] = order
        phase = np.rint(out[:, COL["phase"]]).astype(int)
        lum, teff = 10 ** out[:, COL["log_L"]], 10 ** out[:, COL["log_Teff"]]
        stages = []
        for code in dict.fromkeys(phase.tolist()):
            stages.append({"code": int(code), "name": PHASE_NAMES.get(int(code), f"Phase {code}"),
                           "start_index": int(np.argmax(phase == code))})
        return {
            "mass": mass,
            "feh_requested": feh,
            "feh_used": float(self.feh[fi]),
            "log_age": out[:, COL["log_age"]].round(5).tolist(),
            "log_L": out[:, COL["log_L"]].round(5).tolist(),
            "log_Teff": out[:, COL["log_Teff"]].round(5).tolist(),
            "log_R": out[:, COL["log_R"]].round(5).tolist(),
            "log_g": out[:, COL["log_g"]].round(5).tolist(),
            "star_mass": out[:, COL["mass"]].round(5).tolist(),
            "phase": phase.tolist(),
            "radius_calc": np.log10(radius_rsun(lum, teff)).round(5).tolist(),
            "stages": stages,
            "end_age_yr": float(10 ** out[-1, COL["log_age"]]),
            "fate": fate_annotation(mass),
            "provenance": {"track": "MODEL", "radius_calc": "CALC", "fate": "annotation"},
            "t_sun": T_SUN,
        }
