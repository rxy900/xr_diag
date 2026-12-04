"""Tests for the extended derived-variable set."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from xr_diag import DatasetInspector


def _sounding(nt=2, unstable=False):
    """A (time, plev, lat, lon) atmosphere: t, q, p (hPa), z (geopotential), u, v."""
    lev = np.array(
        [1000.0, 850.0, 700.0, 500.0]
    )
    ny, nx = 3, 4
    L = lev[None, :, None, None]
    H = np.broadcast_to(8.0 * (1000.0 - L), (nt, len(lev), ny, nx)).copy()
    lapse = -10.0 if unstable else -7.5
    T = np.broadcast_to(
        298.0 + lapse * H / 1000.0, (nt, len(lev), ny, nx)
    ).copy()
    Z = np.broadcast_to(9.80665 * H, (nt, len(lev), ny, nx)).copy()
    Q = np.broadcast_to(
        0.014 - 1e-5 * (L - 1000.0), (nt, len(lev), ny, nx)
    ).copy()
    P = np.broadcast_to(L, (nt, len(lev), ny, nx)).copy()
    U = np.broadcast_to(3.0 + 0.001 * H, (nt, len(lev), ny, nx)).copy()
    V = np.broadcast_to(4.0, (nt, len(lev), ny, nx)).copy()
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
            u=da(U, "eastward_wind", "m s-1"),
            v=da(V, "northward_wind", "m s-1"),
        )
    )


def _precip_ds():
    """A (time, lat, lon) precipitation record used for the anomaly products."""
    time = pd.DatetimeIndex(
        ["2000-01-01", "2000-02-01", "2001-01-01", "2001-02-01"]
    )
    vals = np.array([10.0, 20.0, 30.0, 40.0])
    y = np.broadcast_to(vals[:, None, None], (4, 2, 2)).copy()
    return xr.Dataset(
        {
            "tp": (
                ("time", "lat", "lon"),
                y,
                {"standard_name": "precipitation", "units": "mm"},
            )
        },
        coords=dict(time=time, lat=[0.0, 1.0], lon=[0.0, 1.0]),
    )


def test_new_products_flag_implemented_and_function():
    from xr_diag.registry.loader import recipes_by_id

    r = recipes_by_id()
    for rid in [
        "wind_shear",
        "geostrophic_wind",
        "ivt_u",
        "ivt_v",
        "layer_thickness",
        "pressure_thickness",
        "freezing_level",
        "precipitation_anomaly",
        "precipitation_percent_anomaly",
        "cape",
        "cin",
        "lifted_index",
    ]:
        assert r[rid].implemented, rid
        assert r[rid].function, rid


def test_parcel_products_normalize_top_first_axis():
    import xarray as xr
    from xr_diag.compute.metpy_backend import cape, cin, lifted_index

    lev = np.array([400.0, 500.0, 700.0, 850.0, 1000.0])
    z_of = {
        400.0: 7200.0,
        500.0: 5600.0,
        700.0: 3000.0,
        850.0: 1500.0,
        1000.0: 0.0,
    }
    t_of = {lv: 303.0 - 6.0e-3 * z for lv, z in z_of.items()}
    q_of = {
        400.0: 0.001,
        500.0: 0.002,
        700.0: 0.006,
        850.0: 0.012,
        1000.0: 0.018,
    }

    def make(order):
        plev = lev[order]
        coords = dict(time=[0], plev=("plev", plev), lat=[-15.0], lon=[130.0])
        shape = (1, len(plev), 1, 1)
        T = xr.DataArray(
            np.array([t_of[lv] for lv in plev]).reshape(shape),
            dims=("time", "plev", "lat", "lon"),
            coords=coords,
            attrs={"units": "K"},
        )
        Q = xr.DataArray(
            np.array([q_of[lv] for lv in plev]).reshape(shape),
            dims=T.dims,
            coords=coords,
            attrs={"units": "1"},
        )
        P = xr.DataArray(
            np.tile(plev.reshape(shape), (1, 1, 1, 1)),
            dims=T.dims,
            coords=coords,
            attrs={"units": "hPa"},
        )
        return T, Q, P

    top_first = make(np.arange(len(lev)))
    bottom_first = make(np.argsort(-lev))
    for func in (cape, cin, lifted_index):
        va = np.asarray(func(*top_first).values, dtype=float)
        vd = np.asarray(func(*bottom_first).values, dtype=float)
        np.testing.assert_allclose(va, vd, rtol=1e-10)
    assert float(cape(*bottom_first).values.squeeze()) > 0.0
    assert np.isfinite(np.asarray(cin(*top_first).values, dtype=float)).all()


def test_parcel_column_ceiling_drops_corrupt_stratospheric_levels():
    from xr_diag.compute.metpy_backend import cape, cin, lifted_index

    def make(levels, t_of, q_of):
        coords = dict(
            time=[0], plev=("plev", levels), lat=[-15.0], lon=[130.0]
        )
        shape = (1, len(levels), 1, 1)
        T = xr.DataArray(
            np.array([t_of[lv] for lv in levels]).reshape(shape),
            dims=("time", "plev", "lat", "lon"),
            coords=coords,
            attrs={"units": "K"},
        )
        Q = xr.DataArray(
            np.array([q_of[lv] for lv in levels]).reshape(shape),
            dims=T.dims,
            coords=coords,
            attrs={"units": "1"},
        )
        P = xr.DataArray(
            np.tile(
                np.asarray(levels, dtype=float).reshape(shape), (1, 1, 1, 1)
            ),
            dims=T.dims,
            coords=coords,
            attrs={"units": "hPa"},
        )
        return T, Q, P

    t_of = {10.0: 5.0, 100.0: 215.0, 500.0: 255.0, 850.0: 285.0}
    q_of = {10.0: 1e-9, 100.0: 1e-5, 500.0: 3e-3, 850.0: 1e-2}
    full = make([10.0, 100.0, 500.0, 850.0], t_of, q_of)
    capped = make([100.0, 500.0, 850.0], t_of, q_of)
    for func in (cape, cin, lifted_index):
        va = np.asarray(func(*full).values, dtype=float)
        vd = np.asarray(func(*capped).values, dtype=float)
        np.testing.assert_allclose(va, vd, rtol=1e-12)
    assert float(cape(*capped).values.squeeze()) > 0.0


def test_parcel_products_surface_nan_column_is_nan():
    from xr_diag.compute.metpy_backend import cape, cin, lifted_index

    levels = [100.0, 500.0, 850.0, 925.0, 1000.0]
    t_of = {
        100.0: 215.0,
        500.0: 255.0,
        850.0: 285.0,
        925.0: 288.0,
        1000.0: 290.0,
    }
    q_of = {
        100.0: 1e-5,
        500.0: 3e-3,
        850.0: 1e-2,
        925.0: 1.1e-2,
        1000.0: 1.2e-2,
    }

    def make(surface_nan):
        tprof = np.array([t_of[lv] for lv in levels], dtype=float)
        qprof = np.array([q_of[lv] for lv in levels], dtype=float)
        Ta = np.empty((1, len(levels), 2, 1))
        Qa = np.empty((1, len(levels), 2, 1))
        Ta[0, :, 0, 0] = tprof
        Ta[0, :, 1, 0] = tprof
        Qa[0, :, 0, 0] = qprof
        Qa[0, :, 1, 0] = qprof
        if surface_nan:
            Ta[0, -1, 0, 0] = np.nan
            Qa[0, -1, 0, 0] = np.nan
        coords = dict(
            time=[0], plev=("plev", levels), lat=[-15.0, 20.0], lon=[130.0]
        )
        T = xr.DataArray(
            Ta,
            dims=("time", "plev", "lat", "lon"),
            coords=coords,
            attrs={"units": "K"},
        )
        Q = xr.DataArray(
            Qa,
            dims=T.dims,
            coords=coords,
            attrs={"units": "1"},
        )
        P = xr.DataArray(
            np.tile(
                np.asarray(levels, dtype=float).reshape(1, -1, 1, 1),
                (1, 1, 2, 1),
            ),
            dims=T.dims,
            coords=coords,
            attrs={"units": "hPa"},
        )
        return T, Q, P

    below = make(surface_nan=True)
    healthy = make(surface_nan=False)
    for func in (cape, cin, lifted_index):
        out = func(*below)
        assert np.isnan(
            np.asarray(out.isel(lat=0).values, dtype=float)
        ).all(), func.__name__
        good = np.asarray(out.isel(lat=1).values, dtype=float)
        assert np.isfinite(good).all(), func.__name__


def test_parcel_column_ceiling_pa_coordinate():
    from xr_diag.compute.metpy_backend import cape, cin, lifted_index

    plev_pa = np.array([1000.0, 10000.0, 50000.0, 85000.0])
    t_pa = {1000.0: 5.0, 10000.0: 215.0, 50000.0: 255.0, 85000.0: 285.0}
    q_pa = {1000.0: 1e-9, 10000.0: 1e-5, 50000.0: 3e-3, 85000.0: 1e-2}
    t_hpa = {100.0: 215.0, 500.0: 255.0, 850.0: 285.0}
    q_hpa = {100.0: 1e-5, 500.0: 3e-3, 850.0: 1e-2}

    def make(levels, units, t_of, q_of):
        coords = dict(
            time=[0],
            plev=("plev", levels, {"units": units}),
            lat=[-15.0],
            lon=[130.0],
        )
        shape = (1, len(levels), 1, 1)
        T = xr.DataArray(
            np.array([t_of[lv] for lv in levels]).reshape(shape),
            dims=("time", "plev", "lat", "lon"),
            coords=coords,
            attrs={"units": "K"},
        )
        Q = xr.DataArray(
            np.array([q_of[lv] for lv in levels]).reshape(shape),
            dims=T.dims,
            coords=coords,
            attrs={"units": "1"},
        )
        P = xr.DataArray(
            np.asarray(levels, dtype=float),
            dims=("plev",),
            coords={"plev": ("plev", levels, {"units": units})},
            attrs={"units": units},
        )
        return T, Q, P

    full = make(plev_pa, "Pa", t_pa, q_pa)
    capped = make(np.array([100.0, 500.0, 850.0]), "hPa", t_hpa, q_hpa)
    for func in (cape, cin, lifted_index):
        va = np.asarray(func(*full).values, dtype=float)
        vd = np.asarray(func(*capped).values, dtype=float)
        np.testing.assert_allclose(va, vd, rtol=1e-12)


def test_new_products_available_and_compute():
    insp = DatasetInspector(_sounding())
    available = insp.available_products()
    for rid in [
        "wind_shear",
        "geostrophic_wind",
        "ivt_u",
        "ivt_v",
        "layer_thickness",
        "pressure_thickness",
        "freezing_level",
        "cape",
        "cin",
        "lifted_index",
    ]:
        assert rid in available, rid
        out = insp.compute(rid)
        assert np.asarray(out.values).size > 0, rid


def test_wind_shear_value():
    from xr_diag.compute.custom_backend import wind_shear

    ds = _sounding()
    out = wind_shear(ds["u"], ds["v"], ds["z"], dim="plev")
    assert out.dims == ("time", "plev", "lat", "lon")
    assert out.attrs["units"] == "m s-1 km-1"
    np.testing.assert_allclose(out.values, 1.0, rtol=1e-3)


def test_geostrophic_wind_vector():
    from xr_diag.compute.custom_backend import geostrophic_wind

    lat = np.array([10.0, 20.0, 30.0])
    lon = np.array([0.0, 30.0, 60.0, 90.0])
    yy, xx = np.meshgrid(lat, lon, indexing="ij")
    z = xr.DataArray(
        5000.0 + 100.0 * xx,
        dims=("lat", "lon"),
        coords=dict(lat=("lat", lat), lon=("lon", lon)),
        attrs={"units": "m2 s-2"},
    )
    out = geostrophic_wind(z)
    assert out.dims == ("uv", "lat", "lon")
    assert float(out.values[1].max()) > 0.0
    assert out.attrs["units"] == "m s-1"


def test_ivt_components_collapse_and_consistent():
    from xr_diag import DatasetInspector

    insp = DatasetInspector(_sounding())
    iu = insp.compute("ivt_u")
    iv = insp.compute("ivt_v")
    assert iu.dims == ("time", "lat", "lon")
    assert iv.dims == ("time", "lat", "lon")
    mag = insp.compute("ivt_magnitude")
    np.testing.assert_allclose(
        mag.values, np.sqrt(iu.values**2 + iv.values**2), rtol=1e-6
    )


def test_layer_thickness_value():
    from xr_diag.compute.custom_backend import layer_thickness

    ds = _sounding()
    out = layer_thickness(ds["z"], dim="plev")
    assert out.attrs["units"] == "m"
    expected = np.array([1200.0, 1200.0, 1600.0])
    np.testing.assert_allclose(
        out.isel(time=0, lat=0, lon=0).values, expected, rtol=1e-4
    )


def test_pressure_thickness_value():
    from xr_diag.compute.custom_backend import pressure_thickness

    ds = _sounding()
    out = pressure_thickness(ds["p"], dim="plev")
    assert out.attrs["units"] == "Pa"
    expected = np.array([15000.0, 15000.0, 20000.0])
    np.testing.assert_allclose(
        out.isel(time=0, lat=0, lon=0).values, expected, rtol=1e-4
    )


def test_freezing_level_hits_zero_isotherm():
    from xr_diag.compute.custom_backend import freezing_level

    ds = _sounding()
    out = freezing_level(ds["t"], ds["z"], dim="plev")
    assert out.dims == ("time", "lat", "lon")
    assert out.attrs["units"] == "m"
    assert np.isfinite(out.values).all()
    assert (out.values > 1000.0).all() and (out.values < 4000.0).all()


def test_freezing_level_stratospheric_ceiling():
    from xr_diag.compute.custom_backend import freezing_level

    plev = np.array(
        [1000.0, 850.0, 700.0, 500.0, 300.0, 200.0, 100.0, 50.0, 10.0]
    )
    z = np.array(
        [
            100.0,
            1500.0,
            3000.0,
            5500.0,
            9000.0,
            11500.0,
            15500.0,
            20000.0,
            30000.0,
        ]
    )
    t_tropo = np.array(
        [288.0, 276.0, 268.0, 258.0, 248.0, 240.0, 235.0, 230.0, 220.0]
    )
    t_polar = np.array(
        [250.0, 245.0, 240.0, 236.0, 230.0, 225.0, 220.0, 215.0, 280.0]
    )
    coords = dict(plev=("plev", plev), lat=[-60.0, -80.0])
    T = xr.DataArray(
        np.vstack([t_tropo, t_polar]), dims=("lat", "plev"), coords=coords
    )
    Z = xr.DataArray(
        np.vstack([9.80665 * z] * 2), dims=("lat", "plev"), coords=coords
    )
    out = freezing_level(T, Z)
    assert 1500.0 < float(out.sel(lat=-60.0)) < 3000.0
    assert np.isnan(out.sel(lat=-80.0).values)
    legacy = freezing_level(T, Z, ceiling_hpa=None)
    assert float(legacy.sel(lat=-80.0)) > 20000.0


def test_precipitation_anomaly_zero_for_baseline():
    from xr_diag import DatasetInspector

    insp = DatasetInspector(_precip_ds())
    anom = insp.compute("precipitation_anomaly")
    jan = anom.sel(time=anom.time.dt.month == 1).isel(lat=0, lon=0)
    np.testing.assert_allclose(jan.values, [-10.0, 10.0], atol=1e-6)
    pct = insp.compute("precipitation_percent_anomaly")
    assert pct.attrs["units"] == "percent"
    janp = pct.sel(time=pct.time.dt.month == 1).isel(lat=0, lon=0)
    np.testing.assert_allclose(janp.values, [-50.0, 50.0], atol=1e-6)


def test_cape_cin_lifted_shapes_and_stability():
    from xr_diag import DatasetInspector

    stable = DatasetInspector(_sounding(unstable=False))
    cape_s = stable.compute("cape")
    cin_s = stable.compute("cin")
    li_s = stable.compute("lifted_index")
    for out in (cape_s, cin_s, li_s):
        assert out.dims == ("time", "lat", "lon")
        assert np.isfinite(out.values).all()
    assert (cape_s.values >= 0.0).all()

    unstable = DatasetInspector(_sounding(unstable=True))
    cape_u = unstable.compute("cape")
    li_u = unstable.compute("lifted_index")
    assert float(cape_u.values.mean()) >= float(cape_s.values.mean()) - 1e-6
    assert float(li_u.values.mean()) <= float(li_s.values.mean()) + 1e-6


def test_cape_dask_matches_eager():
    """Dask-backed inputs (run under a local cluster) give the same result."""
    from dask.distributed import Client, LocalCluster

    from xr_diag.compute import metpy_backend as mb

    nt, nlev, ny, nx = 2, 13, 6, 8
    lev = np.array(
        [
            1000.0,
            975.0,
            950.0,
            925.0,
            900.0,
            850.0,
            800.0,
            750.0,
            700.0,
            600.0,
            500.0,
            400.0,
            300.0,
        ]
    )
    rng = np.random.default_rng(7)
    L = lev[None, :, None, None]
    H = (
        np.broadcast_to(8.0 * (1000.0 - L), (nt, nlev, ny, nx))
        .astype(float)
        .copy()
    )
    T = np.broadcast_to(
        300.0 - 0.0075 * H, (nt, nlev, ny, nx)
    ).copy() + rng.normal(0, 1.0, (nt, nlev, ny, nx))
    Q = np.broadcast_to(0.014 - 1e-5 * (L - 1000.0), (nt, nlev, ny, nx)).copy()
    P = np.broadcast_to(L, (nt, nlev, ny, nx)).copy() + rng.normal(
        0, 2.0, (nt, nlev, ny, nx)
    )
    coords = dict(
        time=np.arange(nt),
        level=("level", lev),
        lat=np.linspace(-60, 60, ny),
        lon=np.linspace(0, 360, nx),
    )

    def da(a, role, units):
        return xr.DataArray(
            a,
            dims=("time", "level", "lat", "lon"),
            coords=coords,
            attrs={"standard_name": role, "units": units},
        )

    ds = xr.Dataset(
        dict(
            t=da(T, "air_temperature", "K"),
            q=da(Q, "specific_humidity", "1"),
            p=da(P, "air_pressure", "hPa"),
        )
    )
    ser = mb.cape(ds["t"], ds["q"], ds["p"], dim="level")

    with LocalCluster(
        n_workers=8, threads_per_worker=1, processes=True
    ) as cluster:
        with Client(cluster) as client:
            ds_d = ds.chunk({"time": 1, "level": -1, "lat": 1, "lon": 1})
            par = mb.cape(ds_d["t"], ds_d["q"], ds_d["p"], dim="level")
            assert dask_ish(par)
            par = par.compute()
    assert par.dims == ser.dims
    assert np.isfinite(ser.values).any()
    assert np.nanmax(np.abs(ser.values)) > 1.0
    assert np.isfinite(par.values).any()
    np.testing.assert_allclose(
        par.values, ser.values, atol=1e-6, equal_nan=True
    )


def dask_ish(da):
    from dask.array import Array as _DaskArray

    return isinstance(da.data, _DaskArray)


def test_surface_cape_recipe_declared_and_implemented():
    from xr_diag.registry.loader import recipes_by_id

    r = recipes_by_id()["surface_cape"]
    assert r.implemented
    assert r.function == "xr_diag.compute.metpy_backend.surface_cape"
    assert r.produces.name == "surface_convective_available_potential_energy"
    assert r.produces.units == "J/kg"
    assert r.valid_range == [-400, 8000]
    dims = {n.role: getattr(n, "dim", None) for n in r.needs}
    assert dims == {
        "air_temperature": "vertical",
        "specific_humidity": "vertical",
        "air_pressure": "vertical",
        "surface_air_pressure": None,
        "surface_air_temperature": None,
        "surface_specific_humidity": None,
    }


def _surface_cape_ds(bottom_nan=False, surface_nan=False):
    """A (time, plev, lat, lon) stack + (time, lat, lon) surface fields."""
    levels = [1000.0, 925.0, 850.0, 700.0, 500.0]
    t_of = {
        1000.0: 299.0,
        925.0: 292.0,
        850.0: 285.0,
        700.0: 277.0,
        500.0: 264.0,
    }
    q_of = {
        1000.0: 0.014,
        925.0: 0.011,
        850.0: 0.008,
        700.0: 0.005,
        500.0: 0.002,
    }
    nt, ny, nx, nl = 1, 2, 1, len(levels)
    Ta = np.empty((nt, nl, ny, nx))
    Qa = np.empty((nt, nl, ny, nx))
    for k, lv in enumerate(levels):
        Ta[0, k, 0, 0] = t_of[lv]
        Ta[0, k, 1, 0] = t_of[lv]
        Qa[0, k, 0, 0] = q_of[lv]
        Qa[0, k, 1, 0] = q_of[lv]
    if bottom_nan:
        Ta[0, 0, 0, 0] = np.nan
        Ta[0, 1, 0, 0] = np.nan
        Qa[0, 0, 0, 0] = np.nan
        Qa[0, 1, 0, 0] = np.nan
    Pa = np.broadcast_to(
        np.asarray(levels, dtype=float).reshape(1, nl, 1, 1), (nt, nl, ny, nx)
    ).copy()
    coords = dict(
        time=[0], plev=("plev", levels), lat=[-15.0, 20.0], lon=[130.0]
    )
    T = xr.DataArray(
        Ta,
        dims=("time", "plev", "lat", "lon"),
        coords=coords,
        attrs={"standard_name": "air_temperature", "units": "K"},
    )
    Q = xr.DataArray(
        Qa,
        dims=T.dims,
        coords=coords,
        attrs={"standard_name": "specific_humidity", "units": "1"},
    )
    P = xr.DataArray(
        Pa,
        dims=T.dims,
        coords=coords,
        attrs={"standard_name": "air_pressure", "units": "hPa"},
    )
    ps_v = np.array([920.0, 1005.0]).reshape(nt, ny, nx)
    tas_v = np.array([288.5, 300.0]).reshape(nt, ny, nx)
    huss_v = np.array([0.0088, 0.0145]).reshape(nt, ny, nx)
    if surface_nan:
        tas_v[0, 0, 0] = np.nan
    scoords = dict(time=[0], lat=[-15.0, 20.0], lon=[130.0])

    def sda(a, units):
        return xr.DataArray(
            a,
            dims=("time", "lat", "lon"),
            coords=scoords,
            attrs={"units": units},
        )

    return xr.Dataset(
        dict(
            t=T,
            q=Q,
            p=P,
            ps=sda(ps_v, "hPa"),
            tas=sda(tas_v, "K"),
            huss=sda(huss_v, "1"),
        )
    )


def test_surface_cape_unblanks_and_matches_direct_metpy():
    import metpy.calc as mpcalc
    from metpy.units import units as u

    levels = np.array([1000.0, 925.0, 850.0, 700.0, 500.0])

    def _ref_column(psv, tsv, qsv, t_stack, q_stack):
        p_ext = np.concatenate(([psv], levels))
        t_ext = np.concatenate(([tsv], np.asarray(t_stack, dtype=float)))
        q_ext = np.concatenate(([qsv], np.asarray(q_stack, dtype=float)))
        m = np.isfinite(p_ext) & np.isfinite(t_ext) & np.isfinite(q_ext)
        assert m.sum() >= 3
        p_e, t_e, q_e = p_ext[m], t_ext[m], q_ext[m]
        srt = np.argsort(-p_e, kind="stable")
        p_e, t_e, q_e = p_e[srt], t_e[srt], q_e[srt]
        td = mpcalc.dewpoint_from_specific_humidity(
            p_e * u.hPa, q_e * u.dimensionless
        )
        c, _ = mpcalc.surface_based_cape_cin(p_e * u.hPa, t_e * u.kelvin, td)
        return float(c.magnitude)

    ds = _surface_cape_ds(bottom_nan=True)
    insp = DatasetInspector(ds)
    shipped = insp.compute("cape")
    out = insp.compute("surface_cape")
    assert out.dims == ("time", "lat", "lon")
    assert out.attrs["units"] == "J/kg"
    assert out.name == "surface_convective_available_potential_energy"
    assert not np.isfinite(shipped.values[0, 0, 0])
    assert np.isfinite(shipped.values[0, 1, 0])
    assert np.isfinite(out.values).all()
    t_hi = ds["t"].isel(time=0, lat=0, lon=0).values
    q_hi = ds["q"].isel(time=0, lat=0, lon=0).values
    t_oc = ds["t"].isel(time=0, lat=1, lon=0).values
    q_oc = ds["q"].isel(time=0, lat=1, lon=0).values
    ref_hi = _ref_column(920.0, 288.5, 0.0088, t_hi, q_hi)
    ref_oc = _ref_column(1005.0, 300.0, 0.0145, t_oc, q_oc)
    assert np.isclose(out.values[0, 0, 0], ref_hi, rtol=1e-9)
    assert np.isclose(out.values[0, 1, 0], ref_oc, rtol=1e-9)
    assert ref_oc > 0.0


def test_surface_cape_surface_nan_is_nan():
    ds = _surface_cape_ds(surface_nan=True)
    insp = DatasetInspector(ds)
    shipped = insp.compute("cape")
    out = insp.compute("surface_cape")
    assert np.isfinite(shipped.values).all()
    assert not np.isfinite(out.values[0, 0, 0])
    assert np.isfinite(out.values[0, 1, 0])


def test_surface_cape_invariant_when_surface_equals_stack_bottom():
    ds = _surface_cape_ds()
    ds["ps"] = xr.full_like(ds["ps"], 1000.0)
    ds["tas"] = ds["t"].isel(plev=0).broadcast_like(ds["tas"])
    ds["huss"] = ds["q"].isel(plev=0).broadcast_like(ds["huss"])
    insp = DatasetInspector(ds)
    a = insp.compute("cape")
    b = insp.compute("surface_cape")
    assert np.isfinite(a.values).all()
    assert float(a.values[0, 1, 0]) > 0.0
    np.testing.assert_allclose(b.values, a.values, rtol=1e-12)


def test_surface_cape_dask_matches_eager():
    """Dask-backed surface inputs (under a local cluster) agree with eager."""
    from dask.distributed import Client, LocalCluster

    from xr_diag.compute import metpy_backend as mb

    nt, nlev, ny, nx = 2, 13, 6, 8
    lev = np.array(
        [
            1000.0,
            975.0,
            950.0,
            925.0,
            900.0,
            850.0,
            800.0,
            750.0,
            700.0,
            600.0,
            500.0,
            400.0,
            300.0,
        ]
    )
    rng = np.random.default_rng(11)
    L = lev[None, :, None, None]
    H = (
        np.broadcast_to(8.0 * (1000.0 - L), (nt, nlev, ny, nx))
        .astype(float)
        .copy()
    )
    T = np.broadcast_to(
        300.0 - 0.0075 * H, (nt, nlev, ny, nx)
    ).copy() + rng.normal(0, 1.0, (nt, nlev, ny, nx))
    Q = np.broadcast_to(0.014 - 1e-5 * (L - 1000.0), (nt, nlev, ny, nx)).copy()
    P = np.broadcast_to(L, (nt, nlev, ny, nx)).copy() + rng.normal(
        0, 2.0, (nt, nlev, ny, nx)
    )
    coords = dict(
        time=np.arange(nt),
        level=("level", lev),
        lat=np.linspace(-60, 60, ny),
        lon=np.linspace(0, 360, nx),
    )

    def da(a, role, units):
        return xr.DataArray(
            a,
            dims=("time", "level", "lat", "lon"),
            coords=coords,
            attrs={"standard_name": role, "units": units},
        )

    scoords = dict(
        time=np.arange(nt),
        lat=np.linspace(-60, 60, ny),
        lon=np.linspace(0, 360, nx),
    )

    def sda(a, units):
        return xr.DataArray(
            a,
            dims=("time", "lat", "lon"),
            coords=scoords,
            attrs={"units": units},
        )

    PS = 1000.0 + rng.normal(0, 5.0, (nt, ny, nx))
    TAS = 299.0 + rng.normal(0, 1.5, (nt, ny, nx))
    HUSS = 0.013 + rng.normal(0, 0.001, (nt, ny, nx))
    ds = xr.Dataset(
        dict(
            t=da(T, "air_temperature", "K"),
            q=da(Q, "specific_humidity", "1"),
            p=da(P, "air_pressure", "hPa"),
            ps=sda(PS, "hPa"),
            tas=sda(TAS, "K"),
            huss=sda(HUSS, "1"),
        )
    )
    ser = mb.surface_cape(
        ds["t"],
        ds["q"],
        ds["p"],
        ds["ps"],
        ds["tas"],
        ds["huss"],
        dim="level",
    )
    with LocalCluster(
        n_workers=8, threads_per_worker=1, processes=True
    ) as cluster:
        with Client(cluster) as client:
            ds_d = ds.chunk({"time": 1, "level": -1, "lat": 1, "lon": 1})
            par = mb.surface_cape(
                ds_d["t"],
                ds_d["q"],
                ds_d["p"],
                ds_d["ps"],
                ds_d["tas"],
                ds_d["huss"],
                dim="level",
            )
            assert dask_ish(par)
            par = par.compute()
    assert par.dims == ser.dims
    assert np.isfinite(ser.values).any()
    assert np.nanmax(np.abs(ser.values)) > 1.0
    np.testing.assert_allclose(
        par.values, ser.values, atol=1e-6, equal_nan=True
    )


def test_surface_cape_gadi_rep_columns():
    import glob as _glob
    import sys as _sys
    import warnings
    from pathlib import Path as _Path

    if not _glob.glob("/g/data/dk92/catalog/v2/data/barra2-ob53/*.parquet"):
        pytest.skip("BARRA2 catalog not visible (GADI only)")

    _repo = _Path(__file__).resolve().parent.parent
    _scripts = str(_repo / "scripts")
    _sys.path.insert(0, _scripts)
    try:
        import cross_validate_bom as cvb
    finally:
        _sys.path.remove(_scripts)
    for _n in ("ps", "tas", "huss"):
        cvb._VARPAT.setdefault(_n, rf"/1hr/{_n}/")

    month = "202001"
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="The specified chunks separate.*"
        )
        ds1, _ = cvb._load_atmos(
            "1hr", month, ("ta", "ua", "va", "hus", "zg"), 2, 10
        )
    sur = {}
    for name in ("ps", "tas", "huss"):
        d = xr.open_dataset(cvb._resolve(name, month))
        var = d[name] if name in d else d[list(d.data_vars)[0]]
        if "realization" in var.dims:
            var = var.isel(realization=0)
        var = cvb._subsample_grid(var, 10).sel(
            time=ds1["time"].values, method="nearest"
        )
        sur[name] = var.assign_coords(
            time=ds1["time"].values,
            lat=ds1["lat"].values,
            lon=ds1["lon"].values,
        )
    ps = sur["ps"]
    pu = str(ps.attrs.get("units", "")).strip().lower()
    if not pu:
        if (
            np.isfinite(ps.values).any()
            and float(np.nanmedian(ps.values)) > 2000.0
        ):
            ps = (ps / 100.0).assign_attrs(units="hPa")
    merged = xr.merge(
        [
            ds1,
            ps.rename("ps"),
            sur["tas"].rename("tas"),
            sur["huss"].rename("huss"),
        ]
    )
    merged.attrs.setdefault("nci_project", "ob53")
    sel = merged.sel(
        lat=[-19.29, -18.09], lon=[120.02, 140.42], method="nearest"
    )
    out = DatasetInspector(sel).compute("surface_cape").compute()
    for lat, lon, want in (
        (-19.29, 120.02, 3872.1514226470367),
        (-18.09, 140.42, 3757.8459688002044),
    ):
        col = float(
            out.sel(lat=lat, lon=lon, method="nearest").isel(time=0).values
        )
        assert np.isclose(col, want, rtol=1e-9), (lat, lon, col, want)


def _kernel_column_set():
    """The kernel validation columns: the two suite soundings plus a pinned random sample -- (tag, p, t, q) with p descending."""

    def _lv(profile):
        p = np.asarray(list(profile.keys()), float)
        o = np.argsort(-p)
        return p[o], np.array([profile[k] for k in p[o]], float)

    t_of = {10.0: 5.0, 100.0: 215.0, 500.0: 255.0, 850.0: 285.0}
    q_of = {10.0: 1e-9, 100.0: 1e-5, 500.0: 3e-3, 850.0: 1e-2}
    p1, t1 = _lv(t_of)
    _, q1 = _lv(q_of)
    cols = [("suite-unstable", p1, t1, q1)]
    p2, t2 = _lv({k: v - 8.0 for k, v in t_of.items()})
    cols.append(("suite-coldshift", p2, t2, q1))
    rng = np.random.default_rng(7)
    lev = np.array(
        [
            1000.0,
            950.0,
            925.0,
            900.0,
            850.0,
            800.0,
            750.0,
            700.0,
            650.0,
            600.0,
            500.0,
            400.0,
            300.0,
            250.0,
            200.0,
            150.0,
            100.0,
        ]
    )
    for k in range(12):
        H = 8.0 * (1000.0 - lev)
        lapse = rng.uniform(6.0, 10.0)
        t = 298.0 + rng.uniform(-3, 3) - lapse * H / 1000.0
        t = t + rng.normal(0, 0.8, lev.size)
        q = np.clip(
            0.016 * np.exp(-H / 2500.0) + rng.normal(0, 5e-4, lev.size),
            1e-6,
            0.025,
        )
        cols.append((f"rand{k}", lev, t, q))
    return cols


def test_parcel_kernel_registry(monkeypatch):
    from xr_diag.compute import parcel_kernels as pk

    assert pk.PARCEL_KERNEL_DEFAULT == "metpy"
    assert list(pk.PARCEL_KERNELS) == ["metpy", "manual"]
    for spec in pk.PARCEL_KERNELS.values():
        assert spec.modes == ("cape", "cin", "surface_cape")
        assert callable(spec.function)
    assert pk._parcel_kernel().id == "metpy"
    monkeypatch.setenv("XR_DIAG_PARCEL_KERNEL", "manual")
    assert pk._parcel_kernel().id == "manual"
    monkeypatch.setenv("XR_DIAG_PARCEL_KERNEL", "definitely-not-registered")
    assert pk._parcel_kernel().id == "metpy"
    monkeypatch.delenv("XR_DIAG_PARCEL_KERNEL")
    assert pk._parcel_kernel().id == "metpy"
    avail = pk.available_parcel_kernels()
    assert [a[0] for a in avail] == ["metpy", "manual"]
    assert avail[0][1] is True and avail[1][1] is False
    assert all(a[2] and a[3] for a in avail)


def test_manual_kernel_matches_plain_cape_cin():
    import metpy.calc as mpcalc
    from metpy.units import units as u

    from xr_diag.compute import parcel_kernels as pk
    from xr_diag.compute.metpy_backend import _parcel_column

    for tag, p, t, q in _kernel_column_set():
        P = p * u.hPa
        T = t * u.kelvin
        td = mpcalc.dewpoint_from_specific_humidity(P, q * u.dimensionless)
        prof = mpcalc.parcel_profile(P, T[0], td[0])
        c_pl, ci_pl = mpcalc.cape_cin(P, T, td, prof)
        c_m = pk._manual_parcel_cape_cin("cape", p, t, q)
        ci_m = pk._manual_parcel_cape_cin("cin", p, t, q)
        assert np.isclose(c_m, float(c_pl.magnitude), rtol=1e-9, atol=0.0), (
            tag,
            "cape",
            c_m,
            float(c_pl.magnitude),
        )
        assert ci_m == float(ci_pl.magnitude) or np.isclose(
            ci_m, float(ci_pl.magnitude), rtol=1e-9, atol=1e-9
        ), (tag, "cin", ci_m, float(ci_pl.magnitude))
        if tag.startswith("suite"):
            shipped = _parcel_column("cape", p, t, q)
            assert np.isclose(
                shipped, c_m, rtol=1e-9, atol=0.0
            ) and np.isclose(
                c_m, float(c_pl.magnitude), rtol=1e-9, atol=0.0
            ), (tag, shipped, c_m, float(c_pl.magnitude))

    p, t, q = _kernel_column_set()[0][1:]
    assert np.isclose(
        pk._manual_parcel_cape_cin("cape", p, t, q),
        17724.74417188169,
        rtol=1e-9,
        atol=0.0,
    )


def test_manual_kernel_degenerate_rules_and_determinism():
    import metpy.calc as mpcalc
    from metpy.units import units as u

    from xr_diag.compute import parcel_kernels as pk

    def _lv(profile):
        p = np.asarray(list(profile.keys()), float)
        o = np.argsort(-p)
        return p[o], np.array([profile[k] for k in p[o]], float)

    t_inv = {
        1000.0: 280.0,
        925.0: 281.5,
        850.0: 282.0,
        700.0: 278.0,
        500.0: 268.0,
    }
    q_inv = {
        1000.0: 2e-3,
        925.0: 1.5e-3,
        850.0: 1e-3,
        700.0: 5e-4,
        500.0: 2e-4,
    }
    p, t = _lv(t_inv)
    _, q = _lv(q_inv)
    P = p * u.hPa
    T = t * u.kelvin
    td = mpcalc.dewpoint_from_specific_humidity(P, q * u.dimensionless)
    prof = mpcalc.parcel_profile(P, T[0], td[0])
    c_pl, ci_pl = mpcalc.cape_cin(P, T, td, prof)
    assert float(c_pl.magnitude) == 0.0 and float(ci_pl.magnitude) == 0.0
    assert pk._manual_parcel_cape_cin("cape", p, t, q) == 0.0
    assert pk._manual_parcel_cape_cin("cin", p, t, q) == 0.0
    t_of = {10.0: 5.0, 100.0: 215.0, 500.0: 255.0, 850.0: 285.0}
    q_of = {10.0: 1e-9, 100.0: 1e-5, 500.0: 3e-3, 850.0: 1e-2}
    pu, tu = _lv(t_of)
    _, qu = _lv(q_of)
    a1 = pk._manual_parcel_cape_cin("cape", pu, tu, qu)
    a2 = pk._manual_parcel_cape_cin("cape", pu, tu, qu)
    assert a1 == a2
    assert np.isclose(a1, 17724.74417188169, rtol=1e-9, atol=0.0)


def test_parcel_kernels_gadi_band_columns(monkeypatch):
    import glob as _glob
    import sys as _sys
    import warnings
    from pathlib import Path as _Path

    if not _glob.glob("/g/data/dk92/catalog/v2/data/barra2-ob53/*.parquet"):
        pytest.skip("BARRA2 catalog not visible (GADI only)")

    _repo = _Path(__file__).resolve().parent.parent
    _sys.path.insert(0, str(_repo / "scripts"))
    try:
        import cross_validate_bom as cvb
    finally:
        _sys.path.remove(str(_repo / "scripts"))

    month = "202001"
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="The specified chunks separate.*"
        )
        ds1, _ = cvb._load_atmos(
            "1hr", month, ("ta", "ua", "va", "hus", "zg"), 2, 10
        )
    sel = ds1.sel(lat=[-18.09, -19.29], lon=[140.42, 120.02], method="nearest")
    out_metpy = DatasetInspector(sel).compute("cape").compute()
    monkeypatch.setenv("XR_DIAG_PARCEL_KERNEL", "manual")
    out_manual = DatasetInspector(sel).compute("cape").compute()

    band_m = float(
        out_metpy.sel(lat=-18.09, lon=140.42, method="nearest")
        .isel(time=0)
        .values
    )
    band_man = float(
        out_manual.sel(lat=-18.09, lon=140.42, method="nearest")
        .isel(time=0)
        .values
    )
    assert band_m == 0.0, ("the poison must yield exactly 0", band_m)
    assert band_man > 100.0, band_man
    assert abs(band_man - 3269.11) / 3269.11 <= 0.01, (band_man,)

    ctl_m = float(
        out_metpy.sel(lat=-19.29, lon=120.02, method="nearest")
        .isel(time=0)
        .values
    )
    ctl_man = float(
        out_manual.sel(lat=-19.29, lon=120.02, method="nearest")
        .isel(time=0)
        .values
    )
    assert abs(ctl_m - 3495.78) / 3495.78 <= 0.01, (ctl_m,)
    assert abs(ctl_man - 3495.78) / 3495.78 <= 0.01, (ctl_man,)
    assert abs(ctl_man - ctl_m) / max(ctl_m, ctl_man, 1.0) <= 3e-3


def test_manual_kernel_dask_matches_eager_and_deterministic(monkeypatch):
    from dask.distributed import Client, LocalCluster

    from xr_diag.compute import metpy_backend as mb

    nt, nlev, ny, nx = 2, 13, 6, 8
    lev = np.array(
        [
            1000.0,
            975.0,
            950.0,
            925.0,
            900.0,
            850.0,
            800.0,
            750.0,
            700.0,
            600.0,
            500.0,
            400.0,
            300.0,
        ]
    )
    rng = np.random.default_rng(7)
    L = lev[None, :, None, None]
    H = (
        np.broadcast_to(8.0 * (1000.0 - L), (nt, nlev, ny, nx))
        .astype(float)
        .copy()
    )
    T = np.broadcast_to(
        300.0 - 0.0075 * H, (nt, nlev, ny, nx)
    ).copy() + rng.normal(0, 1.0, (nt, nlev, ny, nx))
    Q = np.broadcast_to(0.014 - 1e-5 * (L - 1000.0), (nt, nlev, ny, nx)).copy()
    P = np.broadcast_to(L, (nt, nlev, ny, nx)).copy() + rng.normal(
        0, 2.0, (nt, nlev, ny, nx)
    )
    coords = dict(
        time=np.arange(nt),
        level=("level", lev),
        lat=np.linspace(-60, 60, ny),
        lon=np.linspace(0, 360, nx),
    )

    def da(a, role, units):
        return xr.DataArray(
            a,
            dims=("time", "level", "lat", "lon"),
            coords=coords,
            attrs={"standard_name": role, "units": units},
        )

    ds = xr.Dataset(
        dict(
            t=da(T, "air_temperature", "K"),
            q=da(Q, "specific_humidity", "1"),
            p=da(P, "air_pressure", "hPa"),
        )
    )
    monkeypatch.setenv("XR_DIAG_PARCEL_KERNEL", "manual")
    ser = mb.cape(ds["t"], ds["q"], ds["p"], dim="level")
    assert np.isfinite(ser.values).any()
    assert np.nanmax(np.abs(ser.values)) > 1.0
    ser2 = mb.cape(ds["t"], ds["q"], ds["p"], dim="level")
    np.testing.assert_array_equal(ser.values, ser2.values)

    with LocalCluster(
        n_workers=8, threads_per_worker=1, processes=True
    ) as cluster:
        with Client(cluster) as client:
            ds_d = ds.chunk({"time": 1, "level": -1, "lat": 1, "lon": 1})
            par = mb.cape(ds_d["t"], ds_d["q"], ds_d["p"], dim="level")
            assert dask_ish(par)
            par = par.compute()
    assert par.dims == ser.dims
    np.testing.assert_allclose(
        par.values, ser.values, atol=1e-6, equal_nan=True
    )
