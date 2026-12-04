"""Analytic unit tests for the compute backends and the registry loader."""

import numpy as np
import pytest
import xarray as xr


def make_flat(lat, lon, u=3.0, v=4.0, t=280.0, q=0.005, plev=None, p=None):
    """Build a minimal (time-free, level-free) dataset with CF attrs."""
    import xarray as xr

    shape = (len(lat), len(lon))
    coords = dict(lat=("lat", lat), lon=("lon", lon))
    if plev is not None:
        shape3 = (len(plev),) + shape
        p_arr = np.broadcast_to(
            np.array(plev, dtype=float)[:, None, None], shape3
        )
        base = dict(
            u=(
                ("plev", "lat", "lon"),
                np.broadcast_to(np.full(shape, u), shape3),
                {"standard_name": "eastward_wind", "units": "m s-1"},
            ),
            v=(
                ("plev", "lat", "lon"),
                np.broadcast_to(np.full(shape, v), shape3),
                {"standard_name": "northward_wind", "units": "m s-1"},
            ),
            t=(
                ("plev", "lat", "lon"),
                np.broadcast_to(np.full(shape, t), shape3),
                {"standard_name": "air_temperature", "units": "K"},
            ),
            q=(
                ("plev", "lat", "lon"),
                np.broadcast_to(np.full(shape, q), shape3),
                {"standard_name": "specific_humidity", "units": "1"},
            ),
            p=(
                ("plev", "lat", "lon"),
                p_arr,
                {"standard_name": "air_pressure", "units": "hPa"},
            ),
        )
        coords["plev"] = ("plev", plev)
    else:
        base = dict(
            u=(
                ("lat", "lon"),
                np.full(shape, u),
                {"standard_name": "eastward_wind", "units": "m s-1"},
            ),
            v=(
                ("lat", "lon"),
                np.full(shape, v),
                {"standard_name": "northward_wind", "units": "m s-1"},
            ),
            t=(
                ("lat", "lon"),
                np.full(shape, t),
                {"standard_name": "air_temperature", "units": "K"},
            ),
            q=(
                ("lat", "lon"),
                np.full(shape, q),
                {"standard_name": "specific_humidity", "units": "1"},
            ),
            p=(
                ("lat", "lon"),
                np.full(shape, p),
                {"standard_name": "air_pressure", "units": "hPa"},
            ),
        )

    return xr.Dataset(base, coords=coords)


def test_recipes_load_and_validate():
    from xr_diag.registry.loader import load_recipes

    rcps = load_recipes()
    assert any(r.id == "wind_speed" for r in rcps)
    assert any(r.id == "ivt" for r in rcps)


def test_schema_rejects_bad_function():
    from xr_diag.registry.schema import Recipe, ProducesSpec

    with pytest.raises(Exception):
        Recipe(
            id="x",
            needs=[],
            produces=ProducesSpec(name="x"),
            backend="metpy",
            function="no_dot",
        )


def test_wind_speed_345():
    from xr_diag.compute.metpy_backend import wind_speed

    ds = make_flat([0.0, 1.0], [0.0, 1.0], u=3.0, v=4.0)
    out = wind_speed(ds["u"], ds["v"])
    np.testing.assert_allclose(out.values, 5.0, atol=1e-6)


def test_relative_humidity_and_dewpoint_run():
    from xr_diag.compute.metpy_backend import dewpoint, relative_humidity

    ds = make_flat([0.0, 1.0], [0.0, 1.0], t=280.0, q=0.005, p=850.0)
    rh = relative_humidity(ds["q"], ds["t"], ds["p"])
    td = dewpoint(ds["q"], ds["t"], ds["p"])
    assert rh.dims == ("lat", "lon")
    assert td.dims == ("lat", "lon")
    assert rh.values.shape == (2, 2)
    assert float(rh.values.min()) >= 0.0


def test_wind_vector_stack():
    from xr_diag.compute.custom_backend import wind_vector

    ds = make_flat([0.0, 1.0], [0.0, 1.0], u=3.0, v=4.0)
    out = wind_vector(ds["u"], ds["v"])
    assert "uv" in out.dims
    assert out.dims == ("uv", "lat", "lon")


def test_wind_direction():
    from xr_diag.compute.metpy_backend import wind_direction

    ds = make_flat([0.0, 1.0], [0.0, 1.0], u=1.0, v=0.0)
    out = wind_direction(ds["u"], ds["v"])
    assert out.dims == ("lat", "lon")
    assert 0.0 <= float(out.values.ravel()[0]) < 360.0


def test_moisture_flux():
    from xr_diag.compute.custom_backend import moisture_flux

    ds = make_flat([0.0, 1.0], [0.0, 1.0], u=3.0, v=4.0, q=0.005)
    out = moisture_flux(ds["q"], ds["u"], ds["v"])
    assert out.dims == ("uv", "lat", "lon")


def test_pressure_synthesized_from_level(monkeypatch=None):
    import xarray as xr

    lat = [0.0, 1.0]
    lon = [0.0, 1.0]
    ds = xr.Dataset(
        {
            "u": (
                ("level", "lat", "lon"),
                np.broadcast_to(np.full((2, 2), 3.0), (3, 2, 2)),
                {"standard_name": "eastward_wind"},
            ),
            "v": (
                ("level", "lat", "lon"),
                np.broadcast_to(np.full((2, 2), 4.0), (3, 2, 2)),
                {"standard_name": "northward_wind"},
            ),
        },
        coords={"level": ("level", [1000.0, 850.0, 500.0])},
    )
    ds["level"].attrs["units"] = "hPa"
    from xr_diag.detection.cf_resolver import (
        detect_roles,
        synthesize_air_pressure,
    )

    bindings = detect_roles(ds)
    assert "air_pressure" in bindings
    assert bindings["air_pressure"].via == "synthesis"
    assert bindings["air_pressure"].variable is None
    assert "level" in synthesize_air_pressure(ds).dims


def test_ivt_runs_with_plev():
    from xr_diag.compute.custom_backend import integrated_vapor_transport

    ds = make_flat(
        [0.0, 1.0],
        [0.0, 1.0],
        u=3.0,
        v=4.0,
        q=0.005,
        plev=[850.0, 500.0],
        p=None,
    )
    ds = ds.reset_coords(drop=False)
    out = integrated_vapor_transport(
        ds["q"], ds["u"], ds["v"], ds["p"], dim="plev"
    )
    assert "uv" in out.dims
    assert out.dims == ("uv", "lat", "lon")


def make_grid(lat, lon, n=None):
    """A 2-D (lat, lon) Dataset with smoothly varying wind + fields."""
    import xarray as xr

    yy, xx = np.meshgrid(lat, lon, indexing="ij")
    shape = xx.shape
    u = 8.0 + 0.02 * xx + 0.01 * yy
    v = -4.0 + 0.015 * yy - 0.01 * xx
    coords = dict(lat=("lat", lat), lon=("lon", lon))
    return xr.Dataset(
        {
            "u": (
                ("lat", "lon"),
                u,
                {"standard_name": "eastward_wind", "units": "m s-1"},
            ),
            "v": (
                ("lat", "lon"),
                v,
                {"standard_name": "northward_wind", "units": "m s-1"},
            ),
            "t": (
                ("lat", "lon"),
                np.full(shape, 280.0),
                {"standard_name": "air_temperature", "units": "K"},
            ),
            "q": (
                ("lat", "lon"),
                np.full(shape, 0.005),
                {"standard_name": "specific_humidity", "units": "1"},
            ),
            "p": (
                ("lat", "lon"),
                np.full(shape, 850.0),
                {"standard_name": "air_pressure", "units": "hPa"},
            ),
            "z": (
                ("lat", "lon"),
                np.full(shape, 500.0),
                {"standard_name": "geopotential", "units": "m2 s-2"},
            ),
            "tmax": (
                ("lat", "lon"),
                np.full(shape, 290.0),
                {"standard_name": "air_temperature_max", "units": "K"},
            ),
            "tmin": (
                ("lat", "lon"),
                np.full(shape, 280.0),
                {"standard_name": "air_temperature_min", "units": "K"},
            ),
        },
        coords=coords,
    )


def test_potential_temperature_value():
    from xr_diag.compute.metpy_backend import potential_temperature

    ds = make_flat([0.0, 1.0], [0.0, 1.0], t=280.0, p=850.0)
    out = potential_temperature(ds["t"], ds["p"])
    expected = 280.0 * (1000.0 / 850.0) ** 0.2857
    np.testing.assert_allclose(out.values, expected, rtol=1e-2)
    assert out.name == "potential_temperature"


def test_mixing_ratio_value():
    from xr_diag.compute.metpy_backend import mixing_ratio

    ds = make_flat([0.0, 1.0], [0.0, 1.0], q=0.005)
    out = mixing_ratio(ds["q"])
    np.testing.assert_allclose(out.values, 0.005 / 0.995, rtol=1e-6)
    assert out.name == "mixing_ratio"


def test_virtual_temperature_value():
    from xr_diag.compute.metpy_backend import virtual_temperature

    ds = make_flat([0.0, 1.0], [0.0, 1.0], t=280.0, q=0.005)
    out = virtual_temperature(ds["t"], ds["q"])
    r = 0.005 / 0.995
    expected = 280.0 * (1.0 + 0.61 * r)
    np.testing.assert_allclose(out.values, expected, rtol=1e-3)
    assert out.name == "virtual_temperature"


def test_geopotential_height_value():
    from xr_diag.compute.metpy_backend import geopotential_height

    ds = make_grid([0.0, 1.0], [0.0, 1.0])
    out = geopotential_height(ds["z"])
    np.testing.assert_allclose(out.values, 500.0 / 9.80665, rtol=1e-3)
    assert out.name == "geopotential_height"


def test_coriolis_parameter_value():
    from xr_diag.compute.metpy_backend import coriolis_parameter
    import xarray as xr

    lat = xr.DataArray(
        [0.0, 30.0, 90.0], dims=("lat",), coords={"lat": [0.0, 30.0, 90.0]}
    )
    out = coriolis_parameter(lat)
    omega = 7.2921e-5
    np.testing.assert_allclose(out.values[0], 0.0, atol=1e-9)
    np.testing.assert_allclose(
        out.values[1], 2 * omega * np.sin(np.radians(30)), rtol=1e-3
    )
    np.testing.assert_allclose(out.values[2], 2 * omega, rtol=1e-3)


def test_dynamics_shapes_and_finite():
    from xr_diag.compute.metpy_backend import (
        absolute_vorticity,
        relative_vorticity,
        wind_divergence,
    )

    ds = make_grid(np.linspace(-60, 60, 5), np.linspace(0, 80, 6))
    for fn in (relative_vorticity, wind_divergence):
        out = fn(ds["u"], ds["v"])
        assert out.dims == ("lat", "lon")
        assert np.isfinite(out.values).all()
    lat = ds["lat"].values
    eta = absolute_vorticity(ds["u"], ds["v"], lat)
    assert eta.dims == ("lat", "lon")
    assert np.isfinite(eta.values).all()


def test_moisture_flux_magnitude_value():
    from xr_diag.compute.custom_backend import moisture_flux_magnitude

    ds = make_flat([0.0, 1.0], [0.0, 1.0], u=3.0, v=4.0, q=0.005)
    out = moisture_flux_magnitude(ds["q"], ds["u"], ds["v"])
    np.testing.assert_allclose(out.values, 0.005 * 5.0, rtol=1e-6)


def test_moisture_flux_divergence_shape():
    from xr_diag.compute.custom_backend import moisture_flux_divergence

    ds = make_grid(np.linspace(-50, 50, 5), np.linspace(0, 80, 6))
    out = moisture_flux_divergence(ds["q"], ds["u"], ds["v"])
    assert out.dims == ("lat", "lon")
    assert np.isfinite(out.values).all()


def test_precipitable_water_shape():
    from xr_diag.compute.custom_backend import precipitable_water

    ds = make_flat(
        [0.0, 1.0], [0.0, 1.0], q=0.005, plev=[850.0, 500.0], p=None
    )
    out = precipitable_water(ds["q"], ds["p"], dim="plev")
    assert out.dims == ("lat", "lon")
    assert np.isfinite(out.values).all()


def test_ivt_magnitude_shape():
    from xr_diag.compute.custom_backend import (
        integrated_vapor_transport_magnitude,
    )

    ds = make_flat(
        [0.0, 1.0],
        [0.0, 1.0],
        u=3.0,
        v=4.0,
        q=0.005,
        plev=[850.0, 500.0],
        p=None,
    )
    out = integrated_vapor_transport_magnitude(
        ds["q"], ds["u"], ds["v"], ds["p"], dim="plev"
    )
    assert out.dims == ("lat", "lon")
    assert np.isfinite(out.values).all()


def test_daily_temperature_range_value():
    import xarray as xr
    from xr_diag.compute.custom_backend import daily_temperature_range

    ds = make_flat([0.0, 1.0], [0.0, 1.0])
    tmax = xr.DataArray(
        np.full((2, 2), 290.0),
        dims=("lat", "lon"),
        coords=dict(lat=("lat", [0.0, 1.0]), lon=("lon", [0.0, 1.0])),
    )
    tmin = tmax - 10.0
    out = daily_temperature_range(tmax, tmin)
    np.testing.assert_allclose(out.values, 10.0, rtol=1e-6)


def test_precipitation_rate_and_accumulation():
    import pandas as pd
    import xarray as xr
    from xr_diag.compute.custom_backend import (
        precipitation_accumulation,
        precipitation_rate,
    )

    time = pd.date_range("2021-01-01", periods=4, freq="h")
    prec = xr.DataArray(
        [[[1.0], [1.0]], [[2.0], [2.0]], [[3.0], [3.0]], [[4.0], [4.0]]],
        dims=("time", "lat", "lon"),
        coords=dict(time=time, lat=[0.0, 1.0], lon=[0.0]),
        attrs={"standard_name": "precipitation", "units": "mm"},
    )
    rate = precipitation_rate(prec)
    np.testing.assert_allclose(rate.values, 1.0 / 3600.0, rtol=1e-6)
    acc = precipitation_accumulation(prec)
    np.testing.assert_allclose(acc.values, 10.0, rtol=1e-6)
    assert rate.name == "precipitation_rate"
    assert acc.name == "precipitation_accumulation"


def test_detect_precipitation_alias():
    from xr_diag.detection.cf_resolver import detect_roles
    import xarray as xr

    ds = xr.Dataset(
        {
            "tp": (
                ("time", "lat", "lon"),
                np.zeros((2, 2, 2)),
                {"standard_name": "precipitation", "units": "m"},
            )
        },
        coords=dict(time=[0, 1], lat=[0.0, 1.0], lon=[0.0, 1.0]),
    )
    roles = detect_roles(ds)
    assert "precipitation" in roles


def _clim_ds():
    import pandas as pd
    import xarray as xr

    time = pd.date_range(
        "2000-01-01", periods=24, freq="MS"
    )
    base = np.array([1.0, 2.0, 3.0] * 8)[:24]
    y = np.zeros((24, 2, 2))
    y[:] = base[:, None, None]
    return xr.Dataset(
        {
            "x": (
                ("time", "lat", "lon"),
                y,
                {"standard_name": "air_temperature", "units": "K"},
            )
        },
        coords=dict(time=time, lat=[0.0, 1.0], lon=[0.0, 1.0]),
    )


def test_climatology_groupby_month():
    from xr_diag.compute.statistical_backend import climatology

    ds = _clim_ds()
    out = climatology(ds["x"])
    np.testing.assert_allclose(out.sel(month=1).values, 1.0, rtol=1e-6)
    assert "month" in out.dims


def test_anomaly_internal_baseline():
    from xr_diag.compute.statistical_backend import anomaly

    ds = _clim_ds()
    out = anomaly(ds["x"])
    jan = out.sel(time=out.time.dt.month == 1)
    np.testing.assert_allclose(jan.values, 0.0, atol=1e-9)
    assert "time" in out.dims


def test_standardized_anomaly_finite():
    import pandas as pd
    import xarray as xr
    from xr_diag.compute.statistical_backend import standardized_anomaly

    time = pd.date_range("2000-01-01", periods=36, freq="MS")
    rng = np.random.default_rng(2)
    x = xr.DataArray(
        rng.normal(1.0, 1.0, (36, 2, 2)),
        dims=("time", "lat", "lon"),
        coords=dict(time=time, lat=[0.0, 1.0], lon=[0.0, 1.0]),
    )
    out = standardized_anomaly(x)
    assert np.isfinite(out.values).all()


def test_seasonal_mean():
    from xr_diag.compute.statistical_backend import seasonal_mean

    ds = _clim_ds()
    out = seasonal_mean(ds["x"], season="DJF")
    assert out.dims == ("lat", "lon")
    assert np.isfinite(out.values).all()


def test_generic_products_need_variable():
    from xr_diag import DatasetInspector

    ds = _clim_ds()
    insp = DatasetInspector(ds)
    assert "climatology" in insp.generic_products()
    assert "anomaly" in insp.generic_products()
    with pytest.raises(ValueError):
        insp.compute("anomaly")
    data = insp.compute("anomaly", variable="x")
    assert "time" in data.dims
    assert insp.data_variables() == ["x"]


def _stab_ds():
    import xarray as xr

    lev = np.array([1000.0, 850.0, 700.0, 500.0])
    nt, ny, nx = 2, 3, 4
    shape = (nt, len(lev), ny, nx)
    L = lev[None, :, None, None]
    H = np.broadcast_to(
        8.0 * (1000.0 - L), shape
    ).copy()
    T = np.broadcast_to(
        280.0 - 0.0075 * H, shape
    ).copy()
    Z = np.broadcast_to(9.80665 * H, shape).copy()
    Q = np.broadcast_to(0.01 - 1e-5 * (L - 1000.0), shape).copy()
    P = np.broadcast_to(L, shape).copy()
    coords = dict(
        time=np.arange(nt),
        plev=("plev", lev),
        lat=np.linspace(-20, 20, ny),
        lon=np.linspace(0, 60, nx),
    )

    def da(a, role, units):
        return xr.DataArray(
            a,
            dims=("time", "plev", "lat", "lon"),
            coords=coords,
            attrs={"standard_name": role, "units": units},
        )

    return xr.Dataset(
        dict(
            t=da(T, "air_temperature", "K"),
            q=da(Q, "specific_humidity", "1"),
            p=da(P, "air_pressure", "hPa"),
            z=da(Z, "geopotential", "m2 s-2"),
        )
    )


def test_equivalent_and_wetbulb():
    from xr_diag.compute.metpy_backend import (
        equivalent_potential_temperature,
        wet_bulb_temperature,
    )

    ds = _stab_ds()
    out = equivalent_potential_temperature(ds["t"], ds["q"], ds["p"])
    assert out.dims == ("time", "plev", "lat", "lon")
    assert float(out.min()) > 250.0
    tw = wet_bulb_temperature(ds["t"], ds["q"], ds["p"])
    assert tw.dims == ("time", "plev", "lat", "lon")
    assert np.isfinite(tw.values).all()


def test_lapse_rate():
    from xr_diag.compute.custom_backend import lapse_rate

    ds = _stab_ds()
    out = lapse_rate(ds["t"], ds["z"], dim="plev")
    assert out.dims == ("time", "plev", "lat", "lon")
    np.testing.assert_allclose(out.values, 7.5, rtol=1e-4)


def test_brunt_vaisala():
    from xr_diag.compute.metpy_backend import brunt_vaisala_frequency_squared

    ds = _stab_ds()
    out = brunt_vaisala_frequency_squared(
        ds["t"], ds["p"], ds["z"], dim="plev"
    )
    assert out.dims == ("time", "plev", "lat", "lon")
    assert np.isfinite(out.values).all()
    assert out.attrs["units"] == "s-2"


def test_validate_units_mismatch_blocks():
    from xr_diag import DatasetInspector

    ds = xr.Dataset(
        {
            "t": (
                ("lat", "lon"),
                np.full((2, 2), 280.0),
                {"standard_name": "air_temperature", "units": "m"},
            ),
            "p": (
                ("lat", "lon"),
                np.full((2, 2), 850.0),
                {"standard_name": "air_pressure", "units": "hPa"},
            ),
        },
        coords=dict(lat=[0.0, 1.0], lon=[0.0, 1.0]),
    )
    insp = DatasetInspector(ds)
    with pytest.raises(ValueError) as exc:
        insp.compute("potential_temperature")
    assert "air_temperature" in str(exc.value) and "units" in str(exc.value)


def test_validate_range_mismatch_blocks():
    from xr_diag import DatasetInspector

    ds = xr.Dataset(
        {
            "t": (
                ("lat", "lon"),
                np.full((2, 2), 30000.0),
                {"standard_name": "air_temperature", "units": "K"},
            ),
            "p": (
                ("lat", "lon"),
                np.full((2, 2), 850.0),
                {"standard_name": "air_pressure", "units": "hPa"},
            ),
        },
        coords=dict(lat=[0.0, 1.0], lon=[0.0, 1.0]),
    )
    insp = DatasetInspector(ds)
    with pytest.raises(ValueError) as exc:
        insp.compute("potential_temperature")
    assert "range" in str(exc.value)


def test_validate_accepts_equivalent_units():
    from xr_diag import DatasetInspector

    ds = xr.Dataset(
        {
            "t": (
                ("lat", "lon"),
                np.full((2, 2), 7.0),
                {
                    "standard_name": "air_temperature",
                    "units": "degree_Celsius",
                },
            ),
            "p": (
                ("lat", "lon"),
                np.full((2, 2), 850.0),
                {"standard_name": "air_pressure", "units": "hPa"},
            ),
        },
        coords=dict(lat=[0.0, 1.0], lon=[0.0, 1.0]),
    )
    insp = DatasetInspector(ds)
    out = insp.compute("potential_temperature")
    assert out.name == "potential_temperature"


def test_detects_new_roles():
    from xr_diag.detection.cf_resolver import detect_roles

    ds = make_grid(np.linspace(-30, 30, 3), np.linspace(0, 60, 4))
    roles = detect_roles(ds)
    assert "latitude" in roles
    assert "longitude" in roles
    assert "geopotential" in roles


def _stat_ds():
    import pandas as pd

    time = pd.date_range(
        "2000-01-01", periods=24, freq="MS"
    )
    v = np.broadcast_to(np.arange(24.0)[:, None, None], (24, 2, 2)).copy()
    return xr.Dataset(
        {
            "x": (
                ("time", "lat", "lon"),
                np.broadcast_to(
                    280.0 + 0.1 * np.arange(24.0)[:, None, None], (24, 2, 2)
                ),
                {"standard_name": "air_temperature", "units": "K"},
            )
        },
        coords=dict(time=time, lat=[0.0, 1.0], lon=[0.0, 1.0]),
    )


def test_annual_mean_year_dims():
    from xr_diag.compute.statistical_backend import annual_mean

    ds = _stat_ds()
    out = annual_mean(ds["x"])
    assert "year" in out.dims
    assert out.sizes["year"] == 2


def test_rolling_mean_keeps_time():
    from xr_diag.compute.statistical_backend import rolling_mean

    ds = _stat_ds()
    out = rolling_mean(ds["x"], window=3)
    assert "time" in out.dims
    assert np.isfinite(out.values).all()


def test_linear_trend_constant_is_zero():
    from xr_diag.compute.statistical_backend import linear_trend

    ds = xr.Dataset({}, coords={}).assign(
        x=xr.DataArray(
            np.ones((6, 2, 2)),
            dims=("time", "lat", "lon"),
            coords=dict(
                time=xr.date_range("2000-01-01", periods=6, freq="ME"),
                lat=[0.0, 1.0],
                lon=[0.0, 1.0],
            ),
            attrs={"units": "K"},
        )
    )
    out = linear_trend(ds["x"])
    np.testing.assert_allclose(out.values, 0.0, atol=1e-9)


def test_linear_trend_partial_nan_constant_is_zero():
    from xr_diag.compute.statistical_backend import linear_trend

    vals = np.full((24, 2, 2), np.nan)
    vals[:5] = 280.0
    da = xr.DataArray(
        vals,
        dims=("time", "lat", "lon"),
        coords=dict(
            time=xr.date_range("2005-01-01", periods=24, freq="MS"),
            lat=[0.0, 1.0],
            lon=[0.0, 1.0],
        ),
        attrs={"units": "K"},
    )
    out = linear_trend(da)
    np.testing.assert_allclose(out.values, 0.0, atol=1e-9)


def test_linear_trend_masked_exact_and_degenerate():
    from xr_diag.compute.statistical_backend import linear_trend

    time = xr.date_range("2005-01-01", periods=24, freq="D")
    k = np.arange(24)
    vals = np.full((24, 3), np.nan)
    vals[::2, 0] = 280.0 + k[::2]
    vals[3, 2] = 280.0
    da = xr.DataArray(
        vals, dims=("time", "lon"), coords=dict(time=time, lon=[0.0, 1.0, 2.0])
    )
    out = linear_trend(da)
    np.testing.assert_allclose(out.sel(lon=0.0).values, 365.25, rtol=1e-10)
    assert np.isnan(out.sel(lon=1.0).values)
    assert np.isnan(out.sel(lon=2.0).values)


def test_calendar_stats_min_samples_guard():
    import xarray as xr
    from xr_diag.compute.statistical_backend import (
        anomaly,
        climatology,
        standardized_anomaly,
    )

    one = xr.DataArray(
        280.0 + np.arange(12.0),
        dims=("time",),
        coords=dict(time=xr.date_range("2005-01-01", periods=12, freq="MS")),
    )
    assert np.isnan(anomaly(one).values).all()
    assert np.isnan(standardized_anomaly(one).values).all()
    clim = climatology(one + 2.0)
    ext = anomaly(one, climatology=clim)
    assert np.isfinite(ext.values).all()
    np.testing.assert_allclose(ext.values, -2.0, atol=1e-12)

    two = xr.DataArray(
        280.0 + np.arange(24.0),
        dims=("time",),
        coords=dict(time=xr.date_range("2004-01-01", periods=24, freq="MS")),
    )
    assert np.isfinite(anomaly(two).values).all()
    assert np.isnan(standardized_anomaly(two).values).all()


def test_percentile_and_extreme_frequency():
    from xr_diag.compute.statistical_backend import (
        extreme_frequency,
        percentile,
    )

    ds = _stat_ds()
    p = percentile(ds["x"], p=90)
    assert p.dims == ("lat", "lon")
    n = extreme_frequency(ds["x"], threshold=1000.0)
    np.testing.assert_allclose(n.values, 0.0)


def _ocean_ds():
    lat = np.linspace(-40, 40, 5)
    lon = np.linspace(0, 60, 6)
    return xr.Dataset(
        dict(
            uo=(
                ("lat", "lon"),
                np.full((5, 6), 3.0),
                {
                    "standard_name": "eastward_sea_water_velocity",
                    "units": "m s-1",
                },
            ),
            vo=(
                ("lat", "lon"),
                np.full((5, 6), 4.0),
                {
                    "standard_name": "northward_sea_water_velocity",
                    "units": "m s-1",
                },
            ),
        ),
        coords=dict(lat=("lat", lat), lon=("lon", lon)),
    )


def test_ocean_products():
    from xr_diag import DatasetInspector

    ds = _ocean_ds()
    insp = DatasetInspector(ds)
    roles = insp.detected_roles()
    assert "eastward_sea_water_velocity" in roles
    assert "northward_sea_water_velocity" in roles
    speed = insp.compute("ocean_current_speed")
    np.testing.assert_allclose(speed.values, 5.0, rtol=1e-6)
    vec = insp.compute("ocean_current_vector")
    assert "uv" in vec.dims
    assert insp.compute("ocean_current_direction").dims == ("lat", "lon")


def test_generic_vector_magnitude_and_direction():
    from xr_diag import DatasetInspector

    ds = xr.Dataset(
        dict(
            vx=(
                ("lat", "lon"),
                np.full((5, 6), 3.0),
                {"standard_name": "vector_x", "units": "m s-1"},
            ),
            vy=(
                ("lat", "lon"),
                np.full((5, 6), 4.0),
                {"standard_name": "vector_y", "units": "m s-1"},
            ),
        ),
        coords=dict(
            lat=("lat", np.linspace(-40, 40, 5)),
            lon=("lon", np.linspace(0, 60, 6)),
        ),
    )
    insp = DatasetInspector(ds)
    mag = insp.compute("vector_magnitude")
    np.testing.assert_allclose(mag.values, 5.0, rtol=1e-6)
    assert insp.compute("vector_direction").dims == ("lat", "lon")


def test_generic_products_via_inspector():
    from xr_diag import DatasetInspector

    ds = _stat_ds()
    insp = DatasetInspector(ds)
    for rid in (
        "annual_mean",
        "rolling_mean",
        "linear_trend",
        "percentile",
        "extreme_frequency",
    ):
        assert rid in insp.generic_products(), rid
    out = insp.compute("annual_mean", variable="x")
    assert "year" in out.dims
    with pytest.raises(ValueError):
        insp.compute("annual_mean")
