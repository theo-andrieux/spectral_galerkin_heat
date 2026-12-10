"""Tests for the slice interpolation data path (io_utils/slices.py).

"""

import os

import numpy as np
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")  # no display needed


def _ramp_grid():
    # Structured grid with a linear field T = 2x + 3y + 5z.
    x = np.linspace(0.0, 1.0, 11)
    y = np.linspace(0.0, 1.0, 11)
    z = np.linspace(0.0, 0.5, 6)
    T = 2 * x[None, None, :] + 3 * y[None, :, None] + 5 * z[:, None, None]  # (z, y, x)
    return {"x": x, "y": y, "z": z, "T": T, "type": "structured"}


def test_get_slice_recovers_linear_field_z_normal():
    from spectral_galerkin_heat.io_utils.slices import _get_slice

    data = _ramp_grid()
    cz = 0.25
    U, V, S, *_ = _get_slice(data, "z", center=(0.5, 0.5, cz),
                             width=0.4, height=0.4, resolution=20)
    # z-normal -> plane is X(U)-Y(V); the linear field must be reproduced exactly.
    np.testing.assert_allclose(S, 2 * U + 3 * V + 5 * cz, atol=1e-6)


def test_get_slice_bad_normal_raises():
    # Only x/y/z planes exist; any other normal is a clear error.
    from spectral_galerkin_heat.io_utils.slices import _get_slice

    with pytest.raises(ValueError):
        _get_slice(_ramp_grid(), "w", center=(0.5, 0.5, 0.25), width=0.4, height=0.4)


def test_axis_labels_mapping_and_bad_normal():
    from spectral_galerkin_heat.io_utils.slices import _axis_labels

    assert _axis_labels("z") == ("X (m)", "Y (m)", "x", "y")
    with pytest.raises(ValueError):
        _axis_labels("w")


def test_get_slice_returns_labels_for_normal():
    from spectral_galerkin_heat.io_utils.slices import _get_slice

    *_, xlabel, ylabel = _get_slice(_ramp_grid(), "z", center=(0.5, 0.5, 0.25),
                                    width=0.4, height=0.4, resolution=10)
    assert (xlabel, ylabel) == ("X (m)", "Y (m)")


def test_get_slice_reverse_axis_flips_horizontally():
    from spectral_galerkin_heat.io_utils.slices import _get_slice

    data = _ramp_grid()
    kw = {"center": (0.5, 0.5, 0.25), "width": 0.4, "height": 0.4, "resolution": 20}
    _, _, base, *_ = _get_slice(data, "z", **kw)
    _, _, rev, *_ = _get_slice(data, "z", reverse_axes=("x",), **kw)
    np.testing.assert_allclose(rev, np.fliplr(base), atol=1e-6)


def _float32_top_below(Lz=0.12e-3, n=24):
    # Structured grid saved in float32, as the solver writes it: for Lz = 0.12 mm
    # the stored top node rounds to just below Lz (3 pm inside the domain).
    x = np.linspace(0.0, 1e-3, 21).astype(np.float32)
    y = np.linspace(0.0, 1e-3, 21).astype(np.float32)
    z = (np.arange(n + 1) * (Lz / n)).astype(np.float32)
    assert float(z[-1]) < Lz  # precondition: the cut plane is outside the stored grid
    T = 300.0 + 1e6 * z[:, None, None] + 0.0 * x[None, None, :] + 0.0 * y[None, :, None]
    return {"x": x, "y": y, "z": z, "T": T, "type": "structured"}, Lz


def test_xy_slice_at_surface_survives_float32_rounding():
    # Regression: an xy cut at z = Lz (the surface) came back all NaN when the
    # stored top coordinate was rounded just below Lz.
    from spectral_galerkin_heat.io_utils.slices import _get_slice

    data, Lz = _float32_top_below()
    _, _, S, *_ = _get_slice(data, "z", center=(0.5e-3, 0.5e-3, Lz),
                             width=0.4e-3, height=0.4e-3, resolution=20)
    assert not np.isnan(S).any()
    np.testing.assert_allclose(S, data["T"][-1].max(), rtol=1e-6)


def test_points_really_outside_the_domain_stay_nan():
    # The snap only absorbs rounding: a window outside the domain should show no data.
    from spectral_galerkin_heat.io_utils.slices import _get_slice

    data, Lz = _float32_top_below()
    one_cell = Lz / 24
    _, _, S, *_ = _get_slice(data, "z", center=(0.5e-3, 0.5e-3, Lz + one_cell),
                             width=0.4e-3, height=0.4e-3, resolution=10)
    assert np.isnan(S).all()
