"""End-to-end pipeline test on a synthetic multi-level dataset."""

import numpy as np
import pytest

from xr_diag import DatasetInspector


@pytest.fixture
def ds():
    import xarray as xr
    nt, ny, nx = 2, 5, 6
    lat = np.linspace(-30, 30, ny)
    lon = np.linspace(100, 160, nx)
    lev = np.array([850.0, 500.0])
    time = np.arange(nt)
    rng = np.random.default_rng(1)
    shape = (nt, len(lev), ny, nx)

    shape3 = (nt, ny, nx)

    def field(base, scale, dtype=float, s=None):
        s = s if s is not None else shape
        return np.asarray(base + rng.standard_normal(s) * scale, dtype=dtype)

    ds = xr.Dataset(
        dict(
            u=(("time", "plev", "lat", "lon"), field(0.0, 1.0),
               {"standard_name": "eastward_wind", "units": "m s-1"}),
            v=(("time", "plev", "lat", "lon"), field(0.0, 1.0),
               {"standard_name": "northward_wind", "units": "m s-1"}),
            t=(("time", "plev", "lat", "lon"), field(280.0, 1.0),
               {"standard_name": "air_temperature", "units": "K"}),
            q=(("time", "plev", "lat", "lon"), field(0.005, 1e-4),
               {"standard_name": "specific_humidity", "units": "1"}),
            p=(("time", "plev", "lat", "lon"),
               np.broadcast_to(lev[None, :, None, None], shape),
               {"standard_name": "air_pressure", "units": "hPa"}),
            z=(("time", "plev", "lat", "lon"), field(500.0, 5.0),
               {"standard_name": "geopotential", "units": "m2 s-2"}),
            tmax=(("time", "lat", "lon"), field(290.0, 1.0, s=shape3),
                  {"standard_name": "air_temperature_max", "units": "K"}),
            tmin=(("time", "lat", "lon"), field(280.0, 1.0, s=shape3),
                  {"standard_name": "air_temperature_min", "units": "K"}),
        ),
        coords=dict(time=time, plev=("plev", lev), lat=("lat", lat), lon=("lon", lon)),
    )
    ds["plev"].attrs["units"] = "hPa"
    return ds


def test_detect_roles(ds):
    insp = DatasetInspector(ds)
    roles = insp.detected_roles()
    assert {"eastward_wind", "northward_wind", "air_temperature",
            "specific_humidity", "air_pressure"} <= set(roles)


def test_available_products(ds):
    insp = DatasetInspector(ds)
    available = insp.available_products()
    assert "wind_speed" in available
    assert "wind_vector" in available
    assert "relative_humidity" in available
    assert "dewpoint" in available
    assert "wind_direction" in available
    assert "moisture_flux" in available
    assert "ivt" in available


def test_missing_role_reason(ds):
    insp = DatasetInspector(ds)
    ds2 = ds.drop_vars(["q"])
    insp2 = DatasetInspector(ds2)
    info = insp2.product_info("relative_humidity")
    assert info["status"] == "needs_input"
    assert "specific_humidity" in info["missing"]


def test_compute_full_pipeline(ds):
    insp = DatasetInspector(ds)
    ws = insp.compute("wind_speed")
    assert "wind_speed" in ws.name
    assert ws.ndim == 4

    rh = insp.compute("relative_humidity")
    assert rh.values.shape == ws.values.shape


def test_ivt_pipeline(ds):
    insp = DatasetInspector(ds)
    ivt = insp.compute("ivt")
    assert "uv" in ivt.dims
    assert ivt.dims == ("uv", "time", "lat", "lon")


def test_core_products_available(ds):
    insp = DatasetInspector(ds)
    available = insp.available_products()
    for rid in ["potential_temperature", "virtual_temperature", "mixing_ratio",
                "geopotential_height", "relative_vorticity", "wind_divergence",
                "coriolis_parameter", "absolute_vorticity", "moisture_flux_magnitude",
                "moisture_flux_divergence", "precipitable_water", "ivt_magnitude",
                "daily_temperature_range"]:
        assert rid in available, rid


def test_core_products_compute(ds):
    insp = DatasetInspector(ds)
    shapes = {}
    for rid in ["potential_temperature", "mixing_ratio", "geopotential_height",
                "relative_vorticity", "absolute_vorticity", "moisture_flux_divergence",
                "daily_temperature_range"]:
        out = insp.compute(rid)
        assert np.isfinite(out.values).all(), rid
        shapes[rid] = out.shape
    pw = insp.compute("precipitable_water")
    assert pw.dims == ("time", "lat", "lon")
    ivtmag = insp.compute("ivt_magnitude")
    assert ivtmag.dims == ("time", "lat", "lon")


def test_loader_clips_negative_specific_humidity():
    """Real reanalysis q (e.g. ERA5) carries tiny negative values; the loader must clip specific_humidity to >= 0 so humidity products validate."""
    from xr_diag.intake_loader import _normalize_grid
    import xarray as xr
    ds = xr.Dataset({
        "q": (("time", "plev", "lat", "lon"),
              np.array([[[[-1e-6, -4.7e-7], [0.5, 0.018]]]], dtype="float64"),
              {"standard_name": "specific_humidity", "units": "1"})})
    out = _normalize_grid(ds)
    assert float(out["q"].min().values) >= 0.0
    assert np.asarray(out["q"].values).ravel().tolist() == [0.0, 0.0, 0.5, 0.018]
