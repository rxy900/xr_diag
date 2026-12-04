"""Tests for the level-stacking path (P1): rebuilding a level axis from name-suffixed 2-D fields, the family-file ``stack:`` spec, and the facet-consistent catalog selection for BARRA2/BARPA-style collections."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from xr_diag.canonical.loader import load_table
from xr_diag.canonical.schema import StackSpec
from xr_diag.intake_loader import (
    find_family_catalog,
    select_consistent_rows,
    stack_levels,
)
from xr_diag.api.inspector import DatasetInspector

SPEC = {
    "hpa": {
        "stems": ["ta", "ua", "va", "hus"],
        "suffix": r"\d+",
        "coord": "plev",
        "units": "hPa",
        "coord_standard_name": "air_pressure",
    }
}


def _native_and_flat():
    """The same atmosphere twice: level-as-dimension and level-in-name."""
    lev = np.array([1000.0, 850.0, 700.0, 500.0, 300.0])
    lat = np.linspace(-40.0, 40.0, 6)
    lon = np.linspace(100.0, 170.0, 8)
    nt = 2
    L = lev[None, :, None, None]
    shape = (nt, lev.size, lat.size, lon.size)
    T = np.broadcast_to(288.0 - 6.5e-3 * (1000.0 - L) ** 1.35, shape).copy()
    Q = np.broadcast_to(
        np.clip(8e-3 - 2e-6 * (1000.0 - L) ** 1.6, 1e-4, None), shape
    ).copy()
    U = np.broadcast_to(3.0 + 0.02 * (1000.0 - L), shape).copy()
    V = np.broadcast_to(1.0 - 0.001 * (1000.0 - L), shape).copy()
    time = np.arange(nt)
    coords = dict(
        time=("time", time),
        plev=("plev", lev, {"units": "hPa"}),
        lat=("lat", lat, {"standard_name": "latitude", "units": "degrees_north"}),
        lon=("lon", lon, {"standard_name": "longitude", "units": "degrees_east"}),
    )

    def attrs(sn, un):
        return {"standard_name": sn, "units": un}

    native = xr.Dataset(
        dict(
            t=(("time", "plev", "lat", "lon"), T, attrs("air_temperature", "K")),
            q=(("time", "plev", "lat", "lon"), Q, attrs("specific_humidity", "1")),
            u=(("time", "plev", "lat", "lon"), U, attrs("eastward_wind", "m s-1")),
            v=(("time", "plev", "lat", "lon"), V, attrs("northward_wind", "m s-1")),
        ),
        coords=coords,
    )
    flat = xr.Dataset(coords={k: v for k, v in coords.items() if k != "plev"})
    for i, lv in enumerate(lev):
        n = int(lv)
        flat[f"ta{n}"] = (
            ("time", "lat", "lon"),
            T[:, i],
            attrs("air_temperature", "K"),
        )
        flat[f"hus{n}"] = (
            ("time", "lat", "lon"),
            Q[:, i],
            attrs("specific_humidity", "1"),
        )
        flat[f"ua{n}"] = (
            ("time", "lat", "lon"),
            U[:, i],
            attrs("eastward_wind", "m s-1"),
        )
        flat[f"va{n}"] = (
            ("time", "lat", "lon"),
            V[:, i],
            attrs("northward_wind", "m s-1"),
        )
    return native, flat


def test_stack_levels_rebuilds_plev_axis():
    native, flat = _native_and_flat()
    stacked = stack_levels(flat, SPEC)
    assert set(stacked.data_vars) == {"ta", "hus", "ua", "va"}
    assert stacked["ta"].dims == ("time", "plev", "lat", "lon")
    np.testing.assert_array_equal(stacked["plev"].values, [1000, 850, 700, 500, 300])
    assert stacked["plev"].attrs["units"] == "hPa"
    assert stacked["plev"].attrs["standard_name"] == "air_pressure"
    assert stacked["ta"].attrs["standard_name"] == "air_temperature"
    np.testing.assert_array_equal(stacked["ta"].values, native["t"].values)


def test_stack_levels_products_match_native_columns():
    """The whole point: a stacked collection behaves identically to a level-as-dimension collection for the column products."""
    native, flat = _native_and_flat()
    insp_native = DatasetInspector(native)
    insp_stacked = DatasetInspector(stack_levels(flat, SPEC))
    roles = insp_stacked.detected_roles()
    assert roles["air_pressure"].attrs["units"] == "hPa"
    for pid in ("potential_temperature", "precipitable_water", "cape"):
        np.testing.assert_allclose(
            insp_stacked.compute(pid).values,
            insp_native.compute(pid).values,
            rtol=1e-9,
            err_msg=pid,
        )


def test_stack_levels_skips_agl_and_dim_contest_losers():
    native, flat = _native_and_flat()
    flat = flat.drop_vars("ta500")
    rng = np.random.default_rng(2)
    flat["ta500"] = (
        ("time", "realization", "lat", "lon"),
        rng.normal(265.0, 1.0, (2, 2, 6, 8)),
        {"standard_name": "air_temperature", "units": "K"},
    )
    flat["realization"] = ("realization", np.array([0, 1]))
    flat["ta100m"] = (
        ("time", "lat", "lon"),
        rng.normal(286.0, 0.5, (2, 6, 8)),
        {"standard_name": "air_temperature", "units": "K"},
    )
    stacked = stack_levels(flat, SPEC)
    np.testing.assert_array_equal(stacked["plev"].values, [1000, 850, 700, 300])
    assert stacked["ta"].dims == ("time", "plev", "lat", "lon")
    assert "ta500" in stacked.data_vars and "realization" in stacked["ta500"].dims
    assert "ta100m" in stacked.data_vars, "metre-AGL fields must never stack onto plev"
    roles = DatasetInspector(stacked).detected_roles()
    assert roles["air_temperature"].name == "ta"


def test_stack_levels_raises_on_attribute_disagreement():
    _, flat = _native_and_flat()
    flat["ta700"].attrs["units"] = "degC"
    with pytest.raises(ValueError, match="disagree on 'units'"):
        stack_levels(flat, SPEC)


def test_stack_levels_drops_per_member_scalar_coords():
    """Per-level files often carry scalar level coords (e.g. pressure=850 on the ta850 file); xarray promotes them dataset-wide where they would lie about the whole column."""
    _, flat = _native_and_flat()
    flat["ta850"] = flat["ta850"].assign_coords(pressure=850.0)
    flat["ta500"] = flat["ta500"].assign_coords(pressure=500.0)
    flat["ua850"] = flat["ua850"].assign_coords(source="BARRA2")
    stacked = stack_levels(flat, SPEC)
    assert "pressure" not in stacked["ta"].coords
    assert "pressure" not in stacked.coords
    assert "source" not in stacked["ua"].coords
    np.testing.assert_array_equal(stacked["plev"].values, [1000, 850, 700, 500, 300])


def test_family_stack_spec_exposed_on_table():
    table = load_table()
    fam = table.families["barra2"]
    assert fam.projects == ["ob53"]
    assert fam.stack["hpa"].coord == "plev"
    assert fam.stack["hpa"].units == "hPa"
    assert "zg" in fam.stack["hpa"].stems
    assert load_table().families["barpa"].stack["hpa"].stems == fam.stack["hpa"].stems


def test_stack_spec_schema():
    with pytest.raises(Exception):
        StackSpec(stems=["ta"], suffix=r"\d+", coord="plev", units="banana")
    ok = StackSpec(stems=["ta"], suffix=r"\d+m", coord="height", units="m")
    assert ok.coord_standard_name is None


def _catalog(rows):
    return pd.DataFrame(
        rows,
        columns=["variable", "domain", "run", "version", "file_id", "path"],
    )


def test_select_consistent_rows_prefers_full_coverage():
    df = _catalog(
        [("ta850", "AUS-15", "r1", "v1", "f9", "/aus15/ta850.nc")]
        + [
            (v, "AUST-04", "r1", "v1", f"f{i}", f"/aust04/{v}.nc")
            for i, v in enumerate(["ta850", "ua850", "va850", "hus850"])
        ]
    )
    paths, info = select_consistent_rows(df, r"^(?:ta|ua|va|hus)\d+$")
    assert info["domain"] == "AUST-04"
    assert paths == [f"/aust04/{v}.nc" for v in ["hus850", "ta850", "ua850", "va850"]]


def test_select_consistent_rows_tie_breaks_on_preferred_domain():
    df = _catalog(
        [("ta850", "AUS-15", "r1", "v1", "f1", "/aus15/ta850.nc")]
        + [("ta850", "AUST-04", "r1", "v1", "f2", "/aust04/ta850.nc")]
    )
    _, info = select_consistent_rows(df, r"^ta\d+$")
    assert info["domain"] == "AUST-04"


def test_select_consistent_rows_takes_latest_version():
    df = _catalog(
        [
            ("ta850", "AUST-04", "r1", "v1", "f1", "/old/ta850.nc"),
            ("ta850", "AUST-04", "r1", "v20161110", "f2", "/new/ta850.nc"),
        ]
    )
    paths, info = select_consistent_rows(df, r"^ta\d+$")
    assert paths == ["/new/ta850.nc"]
    assert info["variables"] == ["ta850"]


def test_select_consistent_rows_rejects_no_match():
    with pytest.raises(ValueError, match="no catalog rows match"):
        select_consistent_rows(
            _catalog([("tas", "AUST-04", "r1", "v1", "f1", "/x.nc")]), r"^ta\d+$"
        )


def test_find_family_catalog_probe(tmp_path, monkeypatch):
    monkeypatch.setattr("xr_diag.intake_loader._CMIP5_ESM_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="barra2-ob53"):
        find_family_catalog("barra2", "ob53")
    probed = tmp_path / "barra2-ob53" / "catalog.json"
    probed.parent.mkdir(parents=True)
    probed.write_text("{}")
    assert find_family_catalog("barra2", "ob53") == str(probed)
    assert (
        find_family_catalog("cmip5", "zz99", catalog="/explicit.json")
        == "/explicit.json"
    )
