import numpy as np
import pytest

from astroverse.data.fetch_mist import build_grid
from astroverse.services.evolution import EvolutionGrid


def fake_track(mass, n=300):
    """Synthetic monotone track with the 7 MIST columns (for plumbing tests only)."""
    i = np.arange(n)
    return np.column_stack([
        np.log10(1e6 * (1 + i)) + np.log10(10 / mass), np.log10(mass**3) + 0.001 * i, 3.7 + 0.0001 * i,
        0.1 * np.log10(mass) + 0.0001 * i, 4.4 - 0.001 * i, np.full(n, mass), np.where(i < 200, 0, 2),
    ])


@pytest.fixture()
def grid(tmp_path):
    tr = {f: {m: fake_track(m, 300 if m < 5 else 250) for m in [0.5, 1.0, 2.0, 5.0, 10.0]} for f in [-1.0, 0.0]}
    np.savez(tmp_path / "g.npz", **build_grid(tr))
    return EvolutionGrid(tmp_path / "g.npz")


def test_track_exact_mass(grid):
    t = grid.track(1.0, 0.0)
    assert len(t["log_age"]) == 300 and t["feh_used"] == 0.0
    assert np.all(np.diff(t["log_age"]) >= 0)


def test_interpolation_between_masses(grid):
    t = grid.track(1.4, 0.0)
    lo, hi = grid.track(1.0, 0.0), grid.track(2.0, 0.0)
    assert lo["log_L"][10] < t["log_L"][10] < hi["log_L"][10]


def test_short_track_neighbour_limits_length(grid):
    assert len(grid.track(7.0, 0.0)["log_age"]) == 250


def test_feh_snaps_and_out_of_range(grid):
    assert grid.track(1.0, -0.8)["feh_used"] == -1.0
    with pytest.raises(ValueError):
        grid.track(50.0, 0.0)


def test_fate_annotation_is_not_simulated(grid):
    assert grid.track(1.0, 0.0)["fate"]["simulated"] is False
    assert "white dwarf" in grid.track(1.0, 0.0)["fate"]["title"].lower()
    assert "supernova" in grid.track(10.0, 0.0)["fate"]["title"].lower()


def test_read_track_parses_mist_layout(tmp_path):
    from astroverse.data.fetch_mist import mass_from_name, read_track

    p = tmp_path / "00150M.track.eep"
    head = ["# header line %d" % i for i in range(11)]
    cols = "#  star_age star_mass log_L log_Teff log_R log_g phase extra"
    rows = ["%g 1.5 0.5 3.8 0.2 4.1 0 9" % (1e6 * (i + 1)) for i in range(4)]
    p.write_text("\n".join(head + [cols] + rows) + "\n")
    t = read_track(p)
    assert t.shape == (4, 7) and np.isclose(t[0, 0], 6.0) and mass_from_name(p) == 1.5
