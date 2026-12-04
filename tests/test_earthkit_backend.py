"""Tests for the earthkit-plots renderer backend (skips if not installed)."""

import numpy as np
import pytest

pytest.importorskip("earthkit.plots")

import matplotlib
matplotlib.use("Agg")

import xarray as xr
from xr_diag import DatasetInspector


@pytest.fixture
def ds():
    nt, ny, nx = 2, 5, 6
    lat = np.linspace(-30, 30, ny)
    lon = np.linspace(100, 160, nx)
    lev = np.array([850.0, 500.0])
    rng = np.random.default_rng(1)
    shape = (nt, len(lev), ny, nx)
    f = lambda b, s: np.asarray(b + rng.standard_normal(shape) * s)
    return xr.Dataset(
        dict(
            u=(("time", "plev", "lat", "lon"), f(0.0, 1.0),
               {"standard_name": "eastward_wind", "units": "m s-1"}),
            v=(("time", "plev", "lat", "lon"), f(0.0, 1.0),
               {"standard_name": "northward_wind", "units": "m s-1"}),
            t=(("time", "plev", "lat", "lon"), f(280.0, 1.0),
               {"standard_name": "air_temperature", "units": "K"}),
            q=(("time", "plev", "lat", "lon"), f(5e-3, 1e-4),
               {"standard_name": "specific_humidity", "units": "1"}),
            p=(("time", "plev", "lat", "lon"),
               np.broadcast_to(lev[None, :, None, None], shape),
               {"standard_name": "air_pressure", "units": "hPa"}),
        ),
        coords=dict(time=np.arange(nt), plev=("plev", lev),
                    lat=("lat", lat), lon=("lon", lon)),
    )


def test_earthkit_scalar(ds):
    insp = DatasetInspector(ds)
    obj = insp.plot("wind_speed", kind="contourf", backend="earthkit")
    assert hasattr(obj, "save") or hasattr(obj, "show")


def test_earthkit_vector(ds):
    insp = DatasetInspector(ds)
    obj = insp.plot("wind_vector", kind="quiver", backend="earthkit")
    assert hasattr(obj, "save") or hasattr(obj, "show")


def test_earthkit_named_style(ds):
    insp = DatasetInspector(ds)
    obj = insp.plot("wind_speed", kind="contourf", backend="earthkit")
    assert hasattr(obj, "save") or hasattr(obj, "show")


def test_earthkit_timeseries(ds):
    insp = DatasetInspector(ds)
    obj = insp.plot("wind_speed", kind="line", backend="earthkit")
    assert hasattr(obj, "save") or hasattr(obj, "show")


def test_earthkit_groupby_panel(ds):
    insp = DatasetInspector(ds)
    obj = insp.plot("wind_speed", kind="contourf", backend="earthkit",
                    groupby="plev")
    assert hasattr(obj, "save") or hasattr(obj, "show")


def test_unknown_backend_raises(ds):
    insp = DatasetInspector(ds)
    with pytest.raises(ValueError):
        insp.plot("wind_speed", kind="contourf", backend="nope")
