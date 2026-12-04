import numpy as np
import pytest
import xarray as xr

from xr_diag.plotting.renderer_metpy import _column, _to_hpa, _vertical_dim


def _sounding(dim="plev", top_first=False):
    lev = np.array([1000.0, 850.0, 700.0, 500.0])
    if top_first:
        lev = lev[::-1]
    nt, ny, nx = 2, 3, 4
    L = lev[None, :, None, None]
    H = np.broadcast_to(8.0 * (1000.0 - L), (nt, len(lev), ny, nx))
    T = np.broadcast_to(298.0 - 7.5 * H / 1000.0, (nt, len(lev), ny, nx))
    Q = np.broadcast_to(0.014 - 1e-5 * (L - 1000.0), (nt, len(lev), ny, nx))
    P = np.broadcast_to(L, (nt, len(lev), ny, nx))
    coords = dict(time=np.arange(nt), **{dim: (dim, lev)},
                  lat=np.linspace(-20, 20, ny), lon=np.linspace(0, 60, nx))
    def da(a, rol, u):
        return xr.DataArray(a, dims=("time", dim, "lat", "lon"), coords=coords,
                            attrs={"standard_name": rol, "units": u})
    return xr.Dataset(dict(
        t=da(T, "air_temperature", "K"),
        q=da(Q, "specific_humidity", "1"),
        p=da(P, "air_pressure", "hPa"),
    )), dim


def test_vertical_dim_detects_level_families():
    for dim in ("plev", "level", "lev", "vertical", "pressure_level"):
        ds, d = _sounding(dim=dim)
        assert _vertical_dim(ds) == d


def test_vertical_dim_missing_raises():
    ds = xr.Dataset({"x": (("time", "lat", "lon"),
                           np.zeros((2, 3, 4)), {"units": "1"})})
    with pytest.raises(ValueError):
        _vertical_dim(ds)


def test_to_hpa_converts_millibars():
    p = xr.DataArray(np.array([1000.0, 900.0]), attrs={"units": "millibars"})
    out = _to_hpa(p)
    assert out.attrs["units"] == "hPa"
    np.testing.assert_allclose(out.values, [1000.0, 900.0])


def test_column_selects_lon_lat_nearest():
    ds, dim = _sounding()
    col = _column(ds, dim, lon=59.0, lat=19.0)
    assert len(col) == 5
    p, t, q, u, v = col
    assert p.ndim == 1 and p.shape[0] == ds.sizes[dim]
    assert p.name == "p"


def test_column_selects_indices():
    ds, dim = _sounding()
    p, t, q, u, v = _column(ds, dim, i=2, j=1)
    assert t.shape[0] == ds.sizes[dim]


def test_column_defaults_to_first_point():
    ds, dim = _sounding()
    p, t, q, u, v = _column(ds, dim)
    assert p.ndim == 1 and p.shape[0] == ds.sizes[dim]
    assert p.values[0] == ds["p"].isel(time=0, lat=0, lon=0, **{dim: 0}).values


def test_render_skewt_returns_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from xr_diag.plotting.renderer_metpy import plot as metpy_plot
    ds, dim = _sounding()
    fig = metpy_plot(ds["t"], dataset=ds, kind="skewt", title="capetest")
    assert hasattr(fig, "savefig")
    assert fig.get_size_inches().size == 2
    ax = fig.axes[0]
    assert ax.get_title() == "capetest"
    assert len(ax.lines) >= 2
    plt.close(fig)


def test_render_skewt_top_first_level_axis():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from xr_diag.plotting.renderer_metpy import plot as metpy_plot
    ds, dim = _sounding(top_first=True)
    fig = metpy_plot(ds["t"], dataset=ds, kind="skewt")
    assert hasattr(fig, "savefig")
    ax = fig.axes[0]
    assert len(ax.lines) >= 3
    plt.close(fig)


def test_render_skewt_degenerate_column_no_raise():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from xr_diag.plotting.renderer_metpy import plot as metpy_plot
    ds, dim = _sounding()
    ds["t"] = ds["t"] * 0.0 + 250.0
    ds["q"] = ds["q"] * 0.0 + 0.0005
    fig = metpy_plot(ds["t"], dataset=ds, kind="skewt")
    assert hasattr(fig, "savefig")
    plt.close(fig)


def test_render_skewt_barbs_with_wind():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from xr_diag.plotting.renderer_metpy import plot as metpy_plot
    ds, dim = _sounding()
    ds["u"] = xr.DataArray(np.full(ds["t"].shape, 4.0), dims=ds["t"].dims,
                           coords=ds["t"].coords, attrs={"units": "m s-1"})
    ds["v"] = xr.DataArray(np.full(ds["t"].shape, 2.0), dims=ds["t"].dims,
                           coords=ds["t"].coords, attrs={"units": "m s-1"})
    fig = metpy_plot(ds["t"], dataset=ds, kind="skewt", barbs=True)
    assert hasattr(fig, "savefig")
    assert len(fig.axes[0].collections) >= 1
    plt.close(fig)


def test_to_hpa_scales_pa():
    p = xr.DataArray(np.array([100000.0, 90000.0]), attrs={"units": "Pa"})
    out = _to_hpa(p)
    assert out.attrs["units"] == "hPa"
    np.testing.assert_allclose(out.values, [1000.0, 900.0])


def test_inspector_metpy_backend_dispatches():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from xr_diag import DatasetInspector
    ds, dim = _sounding()
    insp = DatasetInspector(ds)
    fig = insp.plot("cape", backend="metpy", lon=59.0, lat=19.0)
    assert hasattr(fig, "savefig")
    plt.close(fig)
