"""Unit tests for the CMIP6 loader's de-staggering merge and the project-aware catalog fallback (pure synthetic; no GADI access needed)."""

import numpy as np
import pytest
import xarray as xr

from xr_diag.intake_loader import _merge_cmip6, find_cmip6_catalog

WIND_LAT = np.linspace(-90.0, 90.0, 145)
MASS_LAT = np.linspace(-89.375, 89.375, 144)
WIND_LON = np.linspace(0.0, 358.125, 192)
MASS_LON = np.linspace(0.9375, 359.0625, 192)
PLEV = np.array([1000.0, 850.0, 500.0])


def _field(var, lat, lon, seed):
    rng = np.random.default_rng(seed)
    vals = rng.normal(size=(1, PLEV.size, lat.size, lon.size))
    return xr.Dataset(
        {var: (("time", "plev", "lat", "lon"), vals)},
        coords={"time": [0], "plev": PLEV, "lat": lat, "lon": lon},
    )


def _expected_center(vals):
    """Oracle: midpoint-average the wind edge values onto the mass grid (lat first, then lon; the seam re-uses the wrapped first column)."""
    lat_mid = 0.5 * (vals[:, :, :-1, :] + vals[:, :, 1:, :])
    interior = 0.5 * (lat_mid[:, :, :, :-1] + lat_mid[:, :, :, 1:])
    seam = 0.5 * (lat_mid[:, :, :, -1] + lat_mid[:, :, :, 0])
    return np.concatenate([interior, seam[..., None]], axis=-1)


def test_same_grid_takes_plain_merge():
    a = _field("hus", MASS_LAT, MASS_LON, 1)
    b = _field("ta", MASS_LAT, MASS_LON, 2)
    out = _merge_cmip6([a, b])
    xr.testing.assert_identical(out, xr.merge([a, b], compat="override"))


def test_destagger_interpolates_wind_onto_mass_grid():
    wind = [
        _field("ua", WIND_LAT, WIND_LON, 3),
        _field("va", WIND_LAT, WIND_LON, 4),
    ]
    mass = [
        _field("ta", MASS_LAT, MASS_LON, 5),
        _field("hus", MASS_LAT, MASS_LON, 6),
        _field("zg", MASS_LAT, MASS_LON, 7),
    ]
    ds_list = sorted(
        wind + mass, key=lambda d: sorted(d.data_vars)[0]
    )
    out = _merge_cmip6(ds_list)
    assert out["ua"].sizes["lat"] == 144 and out["ua"].sizes["lon"] == 192
    for v, src in (("ua", wind[0]), ("va", wind[1])):
        got = out[v].values
        exp = _expected_center(src[v].values)
        assert np.allclose(got, exp, rtol=0, atol=1e-12)
        assert np.isfinite(got).all()
    xr.testing.assert_identical(out["ta"], mass[0]["ta"])


def test_destagger_tie_break_prefers_earliest_path():
    ds_list = [
        _field("hus", MASS_LAT, MASS_LON, 8),
        _field("ta", MASS_LAT, MASS_LON, 9),
        _field("ua", WIND_LAT, WIND_LON, 10),
        _field("va", WIND_LAT, WIND_LON, 11),
    ]
    out = _merge_cmip6(ds_list)
    assert out["ua"].sizes["lat"] == 144
    exp = _expected_center(ds_list[2]["ua"].values)
    assert np.allclose(out["ua"].values, exp, rtol=0, atol=1e-12)


def test_destagger_stays_lazy():
    import dask.array as da

    vals = da.zeros((1, 3, 145, 192), chunks=(1, 3, 145, 192))
    wind = xr.Dataset(
        {"ua": (("time", "plev", "lat", "lon"), vals)},
        coords={
            "time": [0],
            "plev": PLEV,
            "lat": WIND_LAT,
            "lon": WIND_LON,
        },
    )
    mass = [
        _field("ta", MASS_LAT, MASS_LON, 12),
        _field("hus", MASS_LAT, MASS_LON, 13),
        _field("zg", MASS_LAT, MASS_LON, 14),
    ]
    out = _merge_cmip6([mass[0], mass[1], mass[2], wind])
    assert getattr(out["ua"].data, "chunks", None) is not None


def test_three_distinct_grids_refuse():
    a = _field("hus", MASS_LAT, MASS_LON, 15)
    b = _field("ua", WIND_LAT, WIND_LON, 16)
    c = _field("ta", np.linspace(-60.0, 60.0, 100), WIND_LON, 17)
    with pytest.raises(ValueError, match="distinct grids"):
        _merge_cmip6([a, b, c])


def test_reference_grid_must_lie_inside_source():
    big = [
        _field(v, WIND_LAT, WIND_LON, 18 + i)
        for i, v in enumerate(("ta", "hus", "zg"))
    ]
    small = [_field("ua", MASS_LAT, WIND_LON, 22)]
    with pytest.raises(ValueError, match="lie inside"):
        _merge_cmip6(big + small)


def test_find_cmip6_catalog_project_aware_fallback(tmp_path, monkeypatch):
    dk92 = tmp_path / "dk92"
    dk92.mkdir()
    monkeypatch.setattr("xr_diag.intake_loader._CMIP6_ROOTS", (str(dk92),))
    monkeypatch.setattr(
        "xr_diag.intake_loader._CMIP6_PROJECT_ROOT",
        str(tmp_path) + "/{project}/catalog/v2/esm",
    )
    fs38_local = tmp_path / "fs38" / "catalog" / "v2" / "esm"
    fs38_local.mkdir(parents=True)
    (fs38_local / "catalog.json").write_text("{}")
    assert find_cmip6_catalog("fs38") == str(fs38_local / "catalog.json")
    dk92_fs38 = dk92 / "cmip6-fs38"
    dk92_fs38.mkdir()
    (dk92_fs38 / "catalog.json").write_text("{}")
    assert find_cmip6_catalog("fs38") == str(dk92_fs38 / "catalog.json")
    (dk92_fs38 / "catalog.json").unlink()
    (fs38_local / "catalog.json").unlink()
    with pytest.raises(ValueError) as ei:
        find_cmip6_catalog("fs38")
    assert "oi10" not in str(ei.value)
    oi10_local = tmp_path / "oi10" / "catalog" / "v2" / "esm"
    oi10_local.mkdir(parents=True)
    (oi10_local / "catalog.json").write_text("{}")
    assert find_cmip6_catalog("oi10") == str(oi10_local / "catalog.json")
