import numpy as np

from astroverse.core.physics import absolute_mag, distance_pc, hrd_region, radius_rsun, teff_to_class


def test_absolute_magnitude_matches_distance_modulus():
    m, p = 12.0, 20.0  # 50 pc
    d = distance_pc(p)
    assert np.isclose(d, 50.0)
    assert np.isclose(absolute_mag(m, p), m - 5 * np.log10(d) + 5)


def test_sun_absolute_mag_at_10pc():
    # a star at 10 pc has M == m
    assert np.isclose(absolute_mag(4.83, 100.0), 4.83)


def test_radius_of_sun_is_one():
    assert np.isclose(radius_rsun(1.0, 5772.0), 1.0)


def test_teff_classes():
    got = teff_to_class([3000, 4500, 5772, 6500, 9000, 20000, np.nan])
    assert list(got) == ["M", "K", "G", "F", "A", "OB", ""]


def test_regions():
    # sun-like MS, red giant, white dwarf
    r = hrd_region([0.82, 1.2, 0.2], [4.7, 0.5, 12.0])
    assert list(r) == [0, 1, 2]
