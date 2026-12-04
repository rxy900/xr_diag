"""Value-pinning regression tests for derived-variable correctness."""

import warnings

import numpy as np
import pytest
import xarray as xr

from xr_diag import DatasetInspector

G = 9.80665
LEV_TOP_FIRST = np.array(
    [
        50.0,
        100.0,
        150.0,
        200.0,
        250.0,
        300.0,
        400.0,
        500.0,
        600.0,
        700.0,
        800.0,
        850.0,
        900.0,
        925.0,
        950.0,
        1000.0,
    ]
)


def sounding(
    lev,
    lat=None,
    lon=None,
    unstable=False,
    lev_name="plev",
    lev_units="hPa",
    lat_units=None,
    lon_units=None,
    with_p=True,
    with_wind=True,
    with_z=True,
):
    """Analytic (time, lev, lat, lon) atmosphere; no randomness."""
    lat = np.linspace(-30, 30, 6) if lat is None else lat
    lon = np.linspace(100, 160, 8) if lon is None else lon
    nt = 2
    L = np.asarray(lev)[None, :, None, None]
    shape = (nt, len(lev), len(lat), len(lon))
    H = np.broadcast_to(8.0 * (1000.0 - L), shape).copy()
    lapse = 10.0 if unstable else 7.0
    T = np.broadcast_to(299.0 - lapse * H / 1000.0, shape).copy()
    q_slope = 2.8e-5 if unstable else 1.5e-5
    Q = np.clip(
        np.broadcast_to(0.014 - q_slope * (1000.0 - L), shape), 1e-5, None
    ).copy()
    if unstable:
        T[:, -1] += 6.0
        Q[:, -1] += 0.004
    P = np.broadcast_to(L, shape).copy()
    Z = (G * H).copy()
    U = np.broadcast_to(5.0 + 0.002 * H, shape).copy()
    V = np.broadcast_to(2.0, shape).copy()
    lat_attrs = {"units": lat_units} if lat_units else {}
    lon_attrs = {"units": lon_units} if lon_units else {}
    coords = dict(
        time=np.arange(nt),
        **{lev_name: (lev_name, np.asarray(lev), {"units": lev_units})},
        lat=("lat", np.asarray(lat), lat_attrs),
        lon=("lon", np.asarray(lon), lon_attrs),
    )

    def da(a, role, un):
        return xr.DataArray(
            a,
            dims=("time", lev_name, "lat", "lon"),
            coords=coords,
            attrs={"standard_name": role, "units": un},
        )

    data = dict(
        t=da(T, "air_temperature", "K"), q=da(Q, "specific_humidity", "1")
    )
    if with_p:
        data["p"] = da(P, "air_pressure", "hPa")
    if with_wind:
        data["u"] = da(U, "eastward_wind", "m s-1")
        data["v"] = da(V, "northward_wind", "m s-1")
    if with_z:
        data["z"] = da(Z, "geopotential", "m2 s-2")
    return xr.Dataset(data)


def trapz_reference(ds, dim, field=None, wind=None):
    """Numpy trapezoid top->bottom integral (1/g) * int(field or q*wind) dp."""
    q = ds["q"].values
    p_pa = ds["p"].values * 100.0
    f = q if field is None else q * ds[field].values
    lev = ds[dim].values
    order = np.argsort(lev)[::-1]
    f, p_pa = f[:, order], p_pa[:, order]
    layers = 0.5 * (f[:, :-1] + f[:, 1:])
    dp = p_pa[:, :-1] - p_pa[:, 1:]
    return (layers * dp).sum(1) / G


@pytest.mark.parametrize(
    "lev,label",
    [
        (LEV_TOP_FIRST[::-1], "bottom-first"),
        (LEV_TOP_FIRST, "top-first (WB00-like)"),
    ],
)
def test_lifted_index_matches_parcel_profile_definition(lev, label):
    import metpy.calc as mpcalc
    from metpy.units import units as u

    ds = sounding(lev, unstable=True)
    insp = DatasetInspector(ds)
    li = np.asarray(insp.compute("lifted_index").values)
    i, j = 2, 3
    col_p = ds["p"].isel(time=0, lat=i, lon=j).values
    col_t = ds["t"].isel(time=0, lat=i, lon=j).values
    col_q = ds["q"].isel(time=0, lat=i, lon=j).values
    o = np.argsort(-col_p)
    P, T, Q = col_p[o] * u.hPa, col_t[o] * u.kelvin, col_q[o] * u.dimensionless
    td = mpcalc.dewpoint_from_specific_humidity(P, Q)
    prof = mpcalc.parcel_profile(P, T[0], td[0])
    ref = float(
        np.asarray(mpcalc.lifted_index(P, T, prof).to("K").magnitude).ravel()[
            0
        ]
    )
    assert np.isclose(li[0, i, j], ref, rtol=1e-6), (
        f"{label}: engine LI={li[0, i, j]:.2f} vs metpy reference {ref:.2f} K"
    )
    bug = float(
        np.asarray(mpcalc.lifted_index(P, T, td).to("K").magnitude).ravel()[0]
    )
    assert abs(ref - bug) > 0.5


@pytest.mark.parametrize(
    "lev,label",
    [
        (LEV_TOP_FIRST[::-1], "bottom-first"),
        (LEV_TOP_FIRST, "top-first (WB00-like)"),
    ],
)
def test_cape_cin_match_direct_metpy_column(lev, label):
    import metpy.calc as mpcalc
    from metpy.units import units as u

    ds = sounding(lev, unstable=True)
    insp = DatasetInspector(ds)
    cape = np.asarray(insp.compute("cape").values)
    cin = np.asarray(insp.compute("cin").values)
    i, j = 2, 3
    col_p = ds["p"].isel(time=0, lat=i, lon=j).values
    col_t = ds["t"].isel(time=0, lat=i, lon=j).values
    col_q = ds["q"].isel(time=0, lat=i, lon=j).values
    o = np.argsort(-col_p)
    P, T, Q = col_p[o] * u.hPa, col_t[o] * u.kelvin, col_q[o] * u.dimensionless
    td = mpcalc.dewpoint_from_specific_humidity(P, Q)
    c_ref, ci_ref = mpcalc.surface_based_cape_cin(P, T, td)
    assert np.isclose(cape[0, i, j], float(c_ref.magnitude), rtol=1e-6), label
    assert np.isclose(cin[0, i, j], float(ci_ref.magnitude), rtol=1e-6), label
    assert cape[0, i, j] > 100.0


def test_parcel_products_no_deprecation_warnings():
    ds = sounding(LEV_TOP_FIRST, unstable=True)
    insp = DatasetInspector(ds)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        insp.compute("cape")
        insp.compute("lifted_index")
    dep = [x for x in w if "deprecat" in type(x.message).__name__.lower()]
    assert not dep, (
        f"deprecation warnings leaked: {[str(x.message)[:60] for x in dep]}"
    )
    oob = [
        x
        for x in w
        if "Interpolation point out of data bounds" in str(x.message)
    ]
    assert not oob, (
        f"interpolation warnings leaked: {[str(x.message)[:60] for x in oob]}"
    )


def test_parcel_gufunc_suppresses_interpolation_warning(monkeypatch):
    """Deterministic guard: a column that EMITS the MetPy interpolation warning must not let it escape the gufunc loop (the filter lives inside _parcel_gufunc so dask workers get it too)."""
    from xr_diag.compute import metpy_backend as mb

    def _noisy_column(mode, p, t, q):
        warnings.warn(
            "Interpolation point out of data bounds encountered",
            UserWarning,
        )
        return 7.0

    monkeypatch.setattr(mb, "_parcel_column", _noisy_column)
    nk = 3
    p = np.tile(np.array([[1000.0, 850.0, 500.0]]), (nk, 1))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = mb._parcel_gufunc("cape", p, p, p)
    assert out.shape == (nk,)
    assert np.allclose(out, 7.0)
    oob = [
        x
        for x in w
        if "Interpolation point out of data bounds" in str(x.message)
    ]
    assert not oob, "the interpolation warning escaped the gufunc"


def test_parcel_gufunc_suppresses_dry_level_log0_warning():
    """Deterministic guard, real MetPy path: an exactly-dry level (q == 0, as archives carry after the loader's clip) drives MetPy's dewpoint into log(0) — numpy RuntimeWarnings must not escape the gufunc loop (the np.errstate lives inside _parcel_gufunc so dask workers get it too), while the VALUES keep their semantics: the column still evaluates."""
    from xr_diag.compute import metpy_backend as mb

    p = np.array([[1000.0, 850.0, 500.0, 300.0]] * 2)
    t = np.array([[288.0, 281.0, 262.0, 232.0]] * 2)
    q = np.array(
        [[1e-2, 5e-3, 1e-4, 0.0], [1e-2, 5e-3, 1e-4, 1e-4]]
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = mb._parcel_gufunc("cape", p, t, q)
    assert np.all(np.isfinite(out))
    noisy = [
        x
        for x in w
        if issubclass(x.category, RuntimeWarning)
        and ("log" in str(x.message) or "divide" in str(x.message))
    ]
    assert not noisy, f"dry-level FPE warnings escaped the gufunc: {noisy}"


def test_parcel_chunks_coarse_tasks():
    """Chunk policy: vertical dim stays whole; leading dims split into 4 chunks each (~64 tasks for a realistic wb00-shaped field, not the 4096 16-column tasks that drown process clusters in overhead)."""
    from xr_diag.compute.metpy_backend import _parcel_chunks

    class _Fake:
        dims = ("time", "plev", "lat", "lon")
        sizes = {"time": 32, "plev": 13, "lat": 32, "lon": 64}

    ch = _parcel_chunks(_Fake, "plev")
    assert ch["plev"] == 13
    assert ch["time"] == 8 and ch["lat"] == 8 and ch["lon"] == 16
    n_tasks = 4 * 1 * 4 * 4
    cols_per_task = ch["time"] * ch["lat"] * ch["lon"]
    assert n_tasks == 64 and cols_per_task == 8 * 8 * 16

    class _Tiny:
        dims = ("time", "plev", "lat", "lon")
        sizes = {"time": 2, "plev": 5, "lat": 4, "lon": 4}

    ch2 = _parcel_chunks(_Tiny, "plev")
    assert all(v >= 1 for v in ch2.values())
    assert ch2["plev"] == 5


def test_parcel_compute_builds_chunked_lazy_graph_from_numpy_inputs():
    """Always-lazy parcel path: even EAGER numpy inputs (synthetic cases, materialised loaders) must produce the chunked dask graph — that is what lets an external process cluster parallelise the one-off cape/ cin compute (the threaded fallback stays ~serial but correct)."""
    from dask.array import Array as DaskArray

    ds = sounding(LEV_TOP_FIRST, unstable=True)
    insp = DatasetInspector(ds)
    out = insp.compute("cape")
    assert isinstance(out.data, DaskArray)
    assert len(out.data.dask) > 8
    vals = np.asarray(out.values)
    assert vals.max() > 100.0
    out2 = insp.compute("cape").compute(scheduler="synchronous")
    np.testing.assert_allclose(vals, np.asarray(out2.values))


@pytest.mark.parametrize(
    "lev,label",
    [
        (np.array([850.0, 500.0]), "bottom-first 2-level (demo shape)"),
        (
            np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 300.0]),
            "bottom-first 6-level (ERA5-like)",
        ),
        (LEV_TOP_FIRST, "top-first 16-level (WB00-like)"),
    ],
)
def test_precipitable_water_matches_trapezoid_reference(lev, label):
    ds = sounding(lev)
    insp = DatasetInspector(ds)
    pw = insp.compute("precipitable_water").values
    ref = trapz_reference(ds, "plev")
    assert pw.shape == ref.shape, label
    np.testing.assert_allclose(pw, ref, rtol=1e-9, err_msg=label)
    assert (pw > 0).all(), f"{label}: PW must be positive"


@pytest.mark.parametrize(
    "lev,label",
    [
        (np.array([850.0, 500.0]), "bottom-first 2-level"),
        (
            np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 300.0]),
            "bottom-first 6-level",
        ),
        (LEV_TOP_FIRST, "top-first 16-level"),
    ],
)
def test_ivt_components_match_reference_and_sign(lev, label):
    ds = sounding(lev)
    insp = DatasetInspector(ds)
    iu = insp.compute("ivt_u").values
    iv = insp.compute("ivt_v").values
    ru = trapz_reference(ds, "plev", field="u")
    rv = trapz_reference(ds, "plev", field="v")
    np.testing.assert_allclose(iu, ru, rtol=1e-9, err_msg=label)
    np.testing.assert_allclose(iv, rv, rtol=1e-9, err_msg=label)
    assert (iu > 0).all(), f"{label}: sign flip on a bottom-first axis"


def test_ivt_vector_and_magnitude_consistent():
    ds = sounding(np.array([1000.0, 850.0, 700.0, 500.0]))
    insp = DatasetInspector(ds)
    ivt = insp.compute("ivt")
    mag = insp.compute("ivt_magnitude")
    np.testing.assert_allclose(
        mag.values, np.hypot(ivt.values[0], ivt.values[1]), rtol=1e-9
    )


def test_ivt_era5_level_coord_and_millibars():
    """ERA5 shape: bottom-first 'level' coord (millibars), no explicit p."""
    ds = sounding(
        np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 300.0]),
        lat=np.linspace(60, -60, 7),
        lon=np.linspace(0, 360, 9),
        lat_units="degrees_north",
        lon_units="degrees_east",
        lev_name="level",
        lev_units="millibars",
        with_p=False,
    )
    insp = DatasetInspector(ds)
    assert insp.detected_roles()["air_pressure"].attrs["units"] == "millibars"
    pw = insp.compute("precipitable_water")
    assert (pw.values > 0).all()
    iu = insp.compute("ivt_u")
    assert (iu.values > 0).all()


def _pa_variant(ds):
    """Same dataset with the plev coordinate rescaled to Pa units (CMIP)."""
    return ds.assign_coords(
        plev=("plev", ds["plev"].values * 100.0, {"units": "Pa"})
    )


def test_pressure_coord_pa_binds_air_pressure():
    """CMIP shape: a Pa-valued plev coordinate (values 30000..100000, far outside the raw hPa band) must still bind the air_pressure role, carrying the file's Pa units so downstream consumers convert correctly."""
    lev = np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 300.0])
    ds = _pa_variant(sounding(lev, with_p=False))
    roles = DatasetInspector(ds).detected_roles()
    assert "air_pressure" in roles
    assert roles["air_pressure"].attrs["units"] == "Pa"
    np.testing.assert_allclose(roles["air_pressure"].values, lev * 100.0)


def test_pressure_coord_rejects_non_pressure_units():
    """A depth-like 'lev' axis declaring metres must never become air_pressure, even though its raw values fall inside the hPa sanity band — the false-hit trap the units-aware band check closes."""
    ds = sounding(
        np.array([5.0, 10.0, 50.0, 100.0, 200.0]),
        lev_name="lev",
        lev_units="m",
        with_p=False,
    )
    assert "air_pressure" not in DatasetInspector(ds).detected_roles()


@pytest.mark.parametrize(
    "attrs,label",
    [({"units": None}, "units attr None"), ({}, "units attr absent")],
)
def test_pressure_coord_attributeless_defaults_hpa(attrs, label):
    """WeatherBench reality: an attribute-less plev keeps the hPa band default (the coordinate-synthesis regression guard for the units-aware check)."""
    ds = sounding(np.array([50.0, 100.0, 300.0, 500.0, 1000.0]), with_p=False)
    ds["plev"].attrs = dict(attrs)
    roles = DatasetInspector(ds).detected_roles()
    assert "air_pressure" in roles, label
    assert roles["air_pressure"].attrs["units"] == "hPa", label


def test_products_pa_coord_match_hpa_and_reference():
    """PW/IVT/theta/dewpoint on a Pa-valued plev equal the hPa-coordinate result and the independent trapezoid/MetPy references."""
    lev = np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 300.0])
    ds_hpa = sounding(lev, with_p=False)
    ds_pa = _pa_variant(ds_hpa)
    insp_hpa, insp_pa = DatasetInspector(ds_hpa), DatasetInspector(ds_pa)
    for pid in (
        "precipitable_water",
        "ivt_u",
        "ivt_v",
        "potential_temperature",
        "relative_humidity",
        "dewpoint",
    ):
        a = insp_hpa.compute(pid).values
        b = insp_pa.compute(pid).values
        np.testing.assert_allclose(b, a, rtol=1e-9, err_msg=pid)
    np.testing.assert_allclose(
        insp_pa.compute("precipitable_water").values,
        trapz_reference(sounding(lev), "plev"),
        rtol=1e-9,
    )


def test_parcel_products_pa_coord_match_hpa_and_metpy():
    """cape/cin/lifted_index on a Pa-valued plev equal the hPa result and a direct MetPy column reference — the parcel kernel works in hPa, so Pa must be converted first (the pre-fix code NaN'd every column)."""
    import metpy.calc as mpcalc
    from metpy.units import units as u

    lev = np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 300.0])
    ds_hpa = sounding(lev, unstable=True, with_p=False)
    ds_pa = _pa_variant(ds_hpa)
    insp_hpa, insp_pa = DatasetInspector(ds_hpa), DatasetInspector(ds_pa)
    for pid in ("cape", "cin", "lifted_index"):
        a = insp_hpa.compute(pid).values
        b = insp_pa.compute(pid).values
        np.testing.assert_allclose(b, a, rtol=1e-8, err_msg=pid)
    i, j = 2, 3
    col_p = ds_pa["plev"].values / 100.0
    col_t = ds_pa["t"].isel(time=0, lat=i, lon=j).values
    col_q = ds_pa["q"].isel(time=0, lat=i, lon=j).values
    o = np.argsort(-col_p)
    P, T, Q = col_p[o] * u.hPa, col_t[o] * u.kelvin, col_q[o] * u.dimensionless
    td = mpcalc.dewpoint_from_specific_humidity(P, Q)
    c_ref, ci_ref = mpcalc.surface_based_cape_cin(P, T, td)
    assert np.isclose(
        insp_pa.compute("cape").values[0, i, j],
        float(c_ref.magnitude),
        rtol=1e-6,
    )
    assert np.isclose(
        insp_pa.compute("cin").values[0, i, j],
        float(ci_ref.magnitude),
        rtol=1e-6,
    )
    assert insp_pa.compute("cape").values.max() > 100.0


def test_brunt_vaisala_layer_count_and_midpoint_values():
    from metpy.constants import Cp_d, Rd

    ds = sounding(np.array([1000.0, 850.0, 700.0, 500.0]))
    insp = DatasetInspector(ds)
    n2 = insp.compute("brunt_vaisala_frequency")
    assert n2.sizes["plev"] == 3, "4 levels must give 3 layers (n-1)"
    T, P, Z = ds["t"].values, ds["p"].values, ds["z"].values
    kappa = float((Rd / Cp_d).magnitude)
    theta = T * (1e5 / (P * 100.0)) ** kappa
    z = Z / G
    ref = (
        G
        * (theta[:, 1:] - theta[:, :-1])
        / (0.5 * (theta[:, 1:] + theta[:, :-1]))
        / (z[:, 1:] - z[:, :-1])
    )
    np.testing.assert_allclose(n2.values, ref, rtol=1e-6)


def test_brunt_vaisala_two_levels_nonempty():
    ds = sounding(np.array([850.0, 500.0]))
    insp = DatasetInspector(ds)
    n2 = insp.compute("brunt_vaisala_frequency")
    assert n2.sizes["plev"] == 1
    assert np.isfinite(n2.values).all()


def test_relative_humidity_is_percent():
    ds = sounding(np.array([1000.0, 850.0, 700.0, 500.0, 300.0]))
    insp = DatasetInspector(ds)
    rh = insp.compute("relative_humidity")
    assert rh.attrs["units"] == "percent"
    assert rh.values.min() > 0.0
    assert rh.values.max() <= 100.0 + 1e-6, "subsaturated profile: RH <= 100%"


def _agg():
    import matplotlib

    matplotlib.use("Agg")


def test_skewt_without_explicit_p_variable():
    """WB00/ERA5 reality: pressure only as a level coordinate (top-first)."""
    _agg()
    import matplotlib.pyplot as plt
    from xr_diag.plotting.renderer_metpy import plot as metpy_plot

    ds = sounding(LEV_TOP_FIRST, with_p=False, with_wind=True)
    fig = metpy_plot(ds["t"], dataset=ds, kind="skewt", lat=10.0, lon=140.0)
    try:
        assert len(fig.axes[0].lines) >= 3
    finally:
        plt.close(fig)


def test_skewt_level_coord_bottom_first_with_barbs():
    _agg()
    import matplotlib.pyplot as plt
    from xr_diag.plotting.renderer_metpy import plot as metpy_plot

    ds = sounding(
        np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 300.0]),
        lev_name="level",
        lev_units="millibars",
        with_p=False,
    )
    fig = metpy_plot(ds["t"], dataset=ds, kind="skewt", barbs=True)
    try:
        assert len(fig.axes[0].lines) >= 2
    finally:
        plt.close(fig)


def test_all_valid_ranges_well_formed():
    from xr_diag.registry.loader import recipes_by_id

    r = recipes_by_id()
    checked = [k for k in r if r[k].valid_range]
    assert len(checked) >= 40
    for k in checked:
        lo, hi = r[k].valid_range
        assert lo < hi, k


def test_check_output_range_flags_outlier_and_passes_normal():
    from xr_diag.compute.validate import check_output_range
    from xr_diag.registry.loader import recipes_by_id

    r = recipes_by_id()["precipitable_water"]
    good = xr.DataArray(
        np.full((2, 2), 55.0), dims=("lat", "lon"), attrs={"units": "kg m-2"}
    )
    assert check_output_range(r, good) == []
    bad = xr.DataArray(
        np.full((2, 2), -91.2), dims=("lat", "lon"), attrs={"units": "kg m-2"}
    )
    issues = check_output_range(r, bad)
    assert (
        issues and "precipitable_water" in issues[0] and "outside" in issues[0]
    )


def test_compute_warns_when_output_out_of_range(monkeypatch):
    ds = sounding(np.array([1000.0, 850.0, 700.0, 500.0]))
    insp = DatasetInspector(ds)
    import xr_diag.compute.custom_backend as cb

    real = cb.precipitable_water

    def negative_pw(*a, **k):
        out = real(*a, **k)
        return out * -1.0

    monkeypatch.setattr(cb, "precipitable_water", negative_pw)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        insp.compute("precipitable_water")
    runtime = [
        x
        for x in w
        if issubclass(x.category, RuntimeWarning)
        and "precipitable_water" in str(x.message)
    ]
    assert runtime, "out-of-range output must raise a RuntimeWarning"


def test_validate_output_inspector_api():
    ds = sounding(np.array([1000.0, 850.0, 700.0, 500.0]))
    insp = DatasetInspector(ds)
    assert insp.validate_output("precipitable_water") == []
    planted = xr.DataArray(
        np.full((2, 2, 2), 99999.0),
        dims=("time", "lat", "lon"),
        attrs={"units": "kg m-2"},
    )
    issues = insp.validate_output("precipitable_water", out=planted)
    assert issues


def test_products_compute_within_declared_ranges():
    """Every available range-checked product lands inside its valid_range."""
    ds = sounding(LEV_TOP_FIRST, unstable=True)
    insp = DatasetInspector(ds)
    checked = [
        rid
        for rid in insp.available_products()
        if insp.recipes[rid].valid_range and rid != "geostrophic_wind"
    ]
    assert len(checked) >= 15
    for rid in checked:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = insp.compute(rid)
        issues = insp.validate_output(rid, out=out)
        assert issues == [], f"{rid}: {issues}"


def test_alias_fallback_ignores_coordinates_named_t_and_z():
    """A time coord 't' and a height coord 'z' must never become field roles."""
    ds = xr.Dataset(
        {"temp": (("t", "y", "x"), np.full((3, 2, 2), 280.0), {"units": "K"})},
        coords=dict(
            t=("t", [0, 1, 2]),
            y=("y", [0.0, 1.0]),
            x=("x", [0.0, 1.0]),
            z=("z", [10.0, 20.0, 30.0]),
        ),
    )
    roles = DatasetInspector(ds).detected_roles()
    assert roles["air_temperature"].name == "temp", (
        "must pick the data var, not the 't' coord"
    )
    assert "geopotential" not in roles, (
        "a height coordinate named 'z' is not geopotential"
    )


def _barra_style_2d(standard_name, units, shape=(2, 5, 6), seed=0):
    """A BARRA2-raw style per-level 2-D field (time, lat, lon) with CF attrs."""
    rng = np.random.default_rng(seed)
    return (
        ("time", "lat", "lon"),
        rng.normal(280.0, 1.0, shape),
        {"standard_name": standard_name, "units": units},
    )


def test_cf_multi_match_prefers_column_candidate():
    """ta(plev) + tas both carry CF air_temperature: the column wins (the structural version of the alias table's 3-D-before-surface rule)."""
    lev = np.array([850.0, 500.0, 300.0])
    ds = sounding(lev, with_p=False).rename(
        {"t": "ta", "q": "hus", "u": "ua", "v": "va"}
    )
    rng = np.random.default_rng(3)
    ds["tas"] = (
        ("time", "lat", "lon"),
        rng.normal(288.0, 1.0, (2, 6, 8)),
        {"standard_name": "air_temperature", "units": "K"},
    )
    roles = DatasetInspector(ds).detected_roles()
    assert roles["air_temperature"].name == "ta"
    assert roles["air_temperature"].ndim == 4


def test_cf_multi_match_excludes_cell_methods_extremes():
    """tas + tasmax + tasmin share CF air_temperature; cell_methods separates them: the plain role binds tas, the extremes belong to the extension roles (bound via the alias tier)."""
    rng = np.random.default_rng(4)
    t_attrs = {
        "standard_name": "air_temperature",
        "units": "K",
        "cell_methods": "time: mean",
    }
    mx_attrs = {
        "standard_name": "air_temperature",
        "units": "K",
        "cell_methods": "time: maximum",
    }
    mn_attrs = {
        "standard_name": "air_temperature",
        "units": "K",
        "cell_methods": "time: minimum",
    }
    ds = xr.Dataset(
        dict(
            tas=(
                ("time", "lat", "lon"),
                rng.normal(288.0, 1.0, (2, 5, 6)),
                t_attrs,
            ),
            tasmax=(
                ("time", "lat", "lon"),
                rng.normal(295.0, 1.0, (2, 5, 6)),
                mx_attrs,
            ),
            tasmin=(
                ("time", "lat", "lon"),
                rng.normal(281.0, 1.0, (2, 5, 6)),
                mn_attrs,
            ),
        ),
        coords=dict(
            time=("time", np.arange(2)),
            lat=("lat", np.linspace(-45, 45, 5)),
            lon=("lon", np.linspace(100, 160, 6)),
        ),
    )
    roles = DatasetInspector(ds).detected_roles()
    assert roles["air_temperature"].name == "tas"
    assert roles["air_temperature_max"].name == "tasmax"
    assert roles["air_temperature_min"].name == "tasmin"
    ds2 = ds[["tasmax"]]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        roles2 = DatasetInspector(ds2).detected_roles()
    assert "air_temperature" not in roles2
    assert roles2["air_temperature_max"].name == "tasmax"
    assert any("air_temperature" in str(x.message) for x in w)


def test_cf_multi_match_refuses_indistinguishable_candidates():
    """BARRA2-raw shape: ua10 and ua850 are two 2-D eastward_wind fields with no structural separator -- binding either is a guess, so the role must be refused loudly instead (never a silent wrong-level wind product)."""
    ds = xr.Dataset(
        dict(
            ua10=_barra_style_2d("eastward_wind", "m s-1", seed=1),
            ua850=_barra_style_2d("eastward_wind", "m s-1", seed=2),
        ),
        coords=dict(
            time=("time", np.arange(2)),
            lat=("lat", np.linspace(-45, 45, 5)),
            lon=("lon", np.linspace(100, 160, 6)),
        ),
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        roles = DatasetInspector(ds).detected_roles()
    assert "eastward_wind" not in roles
    assert "ua10" in str(w[0].message) and "ua850" in str(w[0].message)
    assert "wind_speed" not in DatasetInspector(ds).available_products()


def test_cf_multi_match_refuses_mismatched_level_pair():
    """The exact P0 hazard: with ua10 + ua850 ambiguous, eastward_wind must refuse (loudly) while northward_wind may bind its single match -- so wind_speed becomes UNAVAILABLE instead of being computed from two different levels."""
    ds = xr.Dataset(
        dict(
            ua10=_barra_style_2d("eastward_wind", "m s-1", seed=1),
            ua850=_barra_style_2d("eastward_wind", "m s-1", seed=2),
            va850=_barra_style_2d("northward_wind", "m s-1", seed=3),
        ),
        coords=dict(
            time=("time", np.arange(2)),
            lat=("lat", np.linspace(-45, 45, 5)),
            lon=("lon", np.linspace(100, 160, 6)),
        ),
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        roles = DatasetInspector(ds).detected_roles()
    assert "eastward_wind" not in roles
    assert roles["northward_wind"].name == "va850"
    assert any("eastward_wind" in str(x.message) for x in w)
    assert "wind_speed" not in DatasetInspector(ds).available_products()


def test_cf_coord_multi_match_prefers_dimension_coordinate():
    """latitude + lat_vertex (both CF latitude, curvilinear grids): the 1-D dimension coordinate is the role's coordinate, vertices are not."""
    rng = np.random.default_rng(5)
    lat_vals = np.linspace(-45, 45, 5)
    ds = xr.Dataset(
        dict(
            temp=(
                ("time", "lat", "lon"),
                rng.normal(280.0, 1.0, (2, 5, 6)),
                {"units": "K"},
            ),
        ),
        coords=dict(
            time=("time", np.arange(2)),
            lat=(
                "lat",
                lat_vals,
                {"standard_name": "latitude", "units": "degrees_north"},
            ),
            lon=("lon", np.linspace(100, 160, 6)),
            lat_vertex=(
                ("vertices",),
                lat_vals[:-1] + 1.0,
                {"standard_name": "latitude", "units": "degrees_north"},
            ),
        ),
    )
    roles = DatasetInspector(ds).detected_roles()
    assert roles["latitude"].name == "lat"


def test_alias_case_insensitive_wrf_style_names():
    rng = np.random.default_rng(0)
    ds = xr.Dataset(
        dict(
            U=(("south_north", "west_east"), 3.0 + rng.normal(0, 0.1, (4, 5))),
            V=(("south_north", "west_east"), 4.0 + rng.normal(0, 0.1, (4, 5))),
            T=(
                ("south_north", "west_east"),
                290.0 + rng.normal(0, 0.1, (4, 5)),
            ),
            Q=(
                ("south_north", "west_east"),
                0.01 + rng.normal(0, 1e-4, (4, 5)),
            ),
        ),
        coords=dict(
            lat=("south_north", np.linspace(-10, 10, 4)),
            lon=("west_east", np.linspace(100, 140, 5)),
        ),
    )
    insp = DatasetInspector(ds)
    roles = insp.detected_roles()
    assert {
        roles["eastward_wind"].name,
        roles["northward_wind"].name,
        roles["air_temperature"].name,
        roles["specific_humidity"].name,
    } == {"U", "V", "T", "Q"}
    ws = insp.compute("wind_speed")
    np.testing.assert_allclose(
        ws.values, np.hypot(ds["U"].values, ds["V"].values), rtol=1e-6
    )


def test_geopotential_units_required_when_missing():
    """A bare 'z' data variable without units must fail validation clearly, not with a cryptic MetPy error (z may be geopotential, height, or terrain)."""
    ds = xr.Dataset(
        dict(
            z=(
                ("plev", "lat", "lon"),
                np.broadcast_to(
                    np.array([15000.0, 58000.0])[:, None, None], (2, 2, 2)
                ),
            ),
            t=(
                ("plev", "lat", "lon"),
                np.full((2, 2, 2), 280.0),
                {"units": "K"},
            ),
        ),
        coords=dict(
            plev=("plev", [850.0, 500.0]), lat=[0.0, 1.0], lon=[0.0, 1.0]
        ),
    )
    insp = DatasetInspector(ds)
    assert insp.detected_roles()["geopotential"].name == "z", (
        "alias still identifies it"
    )
    issues = insp.validate_inputs("geopotential_height")
    assert any("no units attribute" in s for s in issues), issues
    with pytest.raises(ValueError, match="units"):
        insp.compute("geopotential_height")


def test_geopotential_height_units_rejected():
    """A 'z' with height units (m) is dimensionally wrong for the role."""
    ds = xr.Dataset(
        dict(
            z=(
                ("plev", "lat", "lon"),
                np.broadcast_to(
                    np.array([1500.0, 5800.0])[:, None, None], (2, 2, 2)
                ),
                {"units": "m"},
            )
        ),
        coords=dict(
            plev=("plev", [850.0, 500.0]), lat=[0.0, 1.0], lon=[0.0, 1.0]
        ),
    )
    insp = DatasetInspector(ds)
    issues = insp.validate_inputs("geopotential_height")
    assert any("not compatible" in s for s in issues), issues


def test_normalize_grid_sets_wb_z_units_convention():
    """Catalog loads record the WB00/RT52 'z is geopotential' convention when the file lacks the units attribute (intake_loader._normalize_grid)."""
    from xr_diag.intake_loader import _normalize_grid

    ds = xr.Dataset(
        dict(z=(("lat", "lon"), np.full((2, 2), 60000.0))),
        coords=dict(lat=[0.0, 1.0], lon=[0.0, 1.0]),
    )
    out = _normalize_grid(ds)
    assert out["z"].attrs["units"] == "m2 s-2"
    ds2 = ds.copy()
    ds2["z"].attrs["units"] = "m**2 s**-2"
    assert _normalize_grid(ds2)["z"].attrs["units"] == "m**2 s**-2"
    ds3 = _normalize_grid(ds.copy())
    insp = DatasetInspector(ds3)
    assert insp.validate_inputs("geopotential_height") == []
    np.testing.assert_allclose(
        insp.compute("geopotential_height").values,
        60000.0 / 9.80665,
        rtol=6e-3,
    )


def test_alias_prefers_3d_fields_over_surface_names():
    """A dataset with both column and surface fields keeps the 3-D roles."""
    ds = xr.Dataset(
        dict(
            u=(("plev", "lat", "lon"), np.full((2, 2, 2), 5.0)),
            v=(("plev", "lat", "lon"), np.full((2, 2, 2), 0.0)),
            t=(("plev", "lat", "lon"), np.full((2, 2, 2), 280.0)),
            q=(("plev", "lat", "lon"), np.full((2, 2, 2), 0.005)),
            u10=(("lat", "lon"), np.full((2, 2), 50.0)),
            v10=(("lat", "lon"), np.full((2, 2), 50.0)),
            t2m=(("lat", "lon"), np.full((2, 2), 300.0)),
        ),
        coords=dict(
            plev=("plev", [850.0, 500.0]), lat=[0.0, 1.0], lon=[0.0, 1.0]
        ),
    )
    roles = DatasetInspector(ds).detected_roles()
    assert roles["eastward_wind"].name == "u", "3-D wind must win over u10"
    assert roles["northward_wind"].name == "v"
    assert roles["air_temperature"].name == "t", (
        "3-D temperature must win over t2m"
    )
    surf = ds.drop_vars(["u", "v", "t"])
    roles_surf = DatasetInspector(surf).detected_roles()
    assert roles_surf["eastward_wind"].name == "u10"
    assert roles_surf["air_temperature"].name == "t2m"


def test_coordinate_roles_from_data_vars_curvilinear():
    """2-D lat/lon stored as data variables (curvilinear grids) still resolve."""
    yy, xx = np.meshgrid(
        np.linspace(-30, 30, 4), np.linspace(0, 60, 5), indexing="ij"
    )
    ds = xr.Dataset(
        dict(
            lat2d=(("y", "x"), yy),
            lon2d=(("y", "x"), xx),
            u=(
                ("y", "x"),
                np.full((4, 5), 3.0),
                {"standard_name": "eastward_wind"},
            ),
            v=(
                ("y", "x"),
                np.full((4, 5), 4.0),
                {"standard_name": "northward_wind"},
            ),
        ),
    )
    ds = ds.rename_vars({"lat2d": "lat", "lon2d": "lon"}).set_coords(
        ["lat", "lon"]
    )
    roles = DatasetInspector(ds).detected_roles()
    assert "latitude" in roles and "longitude" in roles


def test_vorticity_divergence_pole_rows_match_spherical_truth():
    """Regression (era5 slice): MetPy's geospatial derivative over-amplifies the zonal derivative ~1/cos**2(phi) on the near-pole rows of a global lat-lon grid — the 88-deg rows came out at ~0.024 s-1 against a spherical truth of ~5e-5 while winds were smooth, and the real era5 run flagged vorticity at 0.18 s-1 with winds <= 150 m/s (impossible at the true 2-deg spacing)."""
    from xr_diag.compute.metpy_backend import (
        absolute_vorticity,
        relative_vorticity,
        wind_divergence,
    )

    R = 6.371e6
    lat = np.arange(90.0, -90.1, -2.0).astype(np.float32)
    lon = np.arange(-180.0, 180.0, 2.0).astype(np.float32)
    la = np.deg2rad(lat.astype(np.float64))[:, None]
    lo = np.deg2rad(lon.astype(np.float64))[None, :]
    A = 30.0
    u = (A * np.sin(2 * lo) * np.cos(3 * la)).astype(np.float32)
    v = (A * np.cos(2 * lo) * np.sin(2 * la)).astype(np.float32)
    uo = xr.DataArray(
        u,
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        attrs={"units": "m s-1"},
    )
    vo = xr.DataArray(
        v,
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        attrs={"units": "m s-1"},
    )
    du_dl = A * 2 * np.cos(2 * lo) * np.cos(3 * la)
    du_dp = -A * 3 * np.sin(2 * lo) * np.sin(3 * la)
    dv_dl = -A * 2 * np.sin(2 * lo) * np.sin(2 * la)
    dv_dp = A * 2 * np.cos(2 * lo) * np.cos(2 * la)
    zeta_true = dv_dl / (R * np.cos(la)) - du_dp / R + u * np.tan(la) / R
    div_true = du_dl / (R * np.cos(la)) + dv_dp / R - v * np.tan(la) / R

    zeta = relative_vorticity(uo, vo)
    div = wind_divergence(uo, vo)
    eta = absolute_vorticity(uo, vo, xr.DataArray(lat, dims=("lat",)))
    for out in (zeta, div, eta):
        assert np.isfinite(out.values).all()
        assert out.dims == ("lat", "lon")
    np.testing.assert_allclose(zeta.values, zeta_true, rtol=0.25, atol=1e-5)
    np.testing.assert_allclose(div.values, div_true, rtol=0.25, atol=1e-5)
    np.testing.assert_allclose(
        eta.values,
        zeta.values + 2 * 7.292e-5 * np.sin(la),
        rtol=0.25,
        atol=2e-5,
    )
    row60 = int(np.argmin(np.abs(lat - 60.0)))
    np.testing.assert_allclose(
        zeta.values[row60], zeta_true[row60], rtol=0.1, atol=1e-6
    )
