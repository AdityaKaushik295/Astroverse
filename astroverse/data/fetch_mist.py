"""Download MIST v1.2 EEP tracks (v/vcrit = 0.4) and build data/processed/mist_grid.npz.

    python -m astroverse.data.fetch_mist                 # default [Fe/H] set
    python -m astroverse.data.fetch_mist --feh 0.0       # one metallicity

Each [Fe/H] tarball is roughly 80 MB. The processed grid holds, per (metallicity, initial
mass), the EEP rows of: log10 age, log L, log Teff, log R, log g, current mass, phase.
"""
from __future__ import annotations

import argparse
import re
import tarfile
from pathlib import Path

import numpy as np
import requests

from astroverse.config import MIST_GRID, PROC, RAW

URL = (
    "https://waps.cfa.harvard.edu/MIST/data/tarballs_v1.2/"
    "MIST_v1.2_feh_{tag}_afe_p0.0_vvcrit0.4_EEPS.txz"
)
DEFAULT_FEH = [-2.0, -1.0, -0.5, 0.0, 0.25]
MASS_RANGE = (0.1, 100.0)
COLUMNS = ["star_age", "log_L", "log_Teff", "log_R", "log_g", "star_mass", "phase"]


def feh_tag(feh: float) -> str:
    return f"{'m' if feh < 0 else 'p'}{abs(feh):.2f}"


def read_track(path: Path) -> np.ndarray:
    """Read a .track.eep file -> (n_eep, 7) array (see COLUMNS). Row index = EEP index."""
    d = np.genfromtxt(path, skip_header=11, names=True)
    out = np.column_stack([d[c] for c in COLUMNS]).astype(np.float64)
    out[:, 0] = np.log10(np.clip(out[:, 0], 1.0, None))  # age -> log10 yr
    return out


def mass_from_name(path: Path) -> float:
    m = re.match(r"(\d{5})M", path.name)
    if not m:
        raise ValueError(f"unexpected track file name {path.name}")
    return int(m.group(1)) / 100.0


def build_grid(tracks: dict) -> dict:
    """tracks[feh][mass] -> (n, 7). Returns arrays for np.savez (pure function, unit-testable)."""
    fehs = sorted(tracks)
    masses = sorted(set.intersection(*[set(tracks[f]) for f in fehs]))
    n_eep = max(len(tracks[f][m]) for f in fehs for m in masses)
    grid = np.full((len(fehs), len(masses), n_eep, 7), np.nan, dtype=np.float32)
    counts = np.zeros((len(fehs), len(masses)), dtype=np.int32)
    for i, f in enumerate(fehs):
        for j, m in enumerate(masses):
            t = tracks[f][m]
            grid[i, j, : len(t)] = t
            counts[i, j] = len(t)
    return {"feh": np.array(fehs), "mass": np.array(masses), "grid": grid, "n_eep": counts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feh", type=float, nargs="+", default=DEFAULT_FEH)
    args = ap.parse_args()
    raw = RAW / "mist"
    raw.mkdir(parents=True, exist_ok=True)
    tracks: dict = {}
    for feh in args.feh:
        tag = feh_tag(feh)
        tarpath = raw / f"feh_{tag}.txz"
        outdir = raw / f"feh_{tag}"
        if not tarpath.exists():
            print(f"Downloading [Fe/H]={feh:+.2f} ...")
            with requests.get(URL.format(tag=tag), stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tarpath, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
        if not outdir.exists():
            with tarfile.open(tarpath, "r:xz") as tf:
                tf.extractall(outdir)
        tracks[feh] = {}
        for p in sorted(outdir.rglob("*.track.eep")):
            m = mass_from_name(p)
            if MASS_RANGE[0] <= m <= MASS_RANGE[1]:
                tracks[feh][m] = read_track(p)
        print(f"  [Fe/H]={feh:+.2f}: {len(tracks[feh])} tracks")
    PROC.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MIST_GRID, **build_grid(tracks))
    print(f"Wrote {MIST_GRID}")


if __name__ == "__main__":
    main()
