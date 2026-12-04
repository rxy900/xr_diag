"""FrameRenderer (figure-reuse engine) tests with a REAL matplotlib Agg backend and fake earthkit/cartopy modules."""

import sys
import types

import numpy as np
import pytest

xr = pytest.importorskip("xarray")

import matplotlib  # noqa

matplotlib.use("Agg")

from xr_diag.plotting import renderer_earthkit as rek  # noqa


class _FakeMap:
    def __init__(self, ax, domain=None):
        self._domain = domain
        self.post_domain_writes = []
        self.current_ax = ax

    @property
    def domain(self):
        return self._domain

    @domain.setter
    def domain(self, value):
        self.post_domain_writes.append(value)
        self._domain = value

    def coastlines(self):
        pass

    def gridlines(self):
        pass


class _FakeFigure:
    """Wraps a real matplotlib figure; add_map records and returns a map over a real axes; save really renders."""

    def __init__(self, real_fig):
        self.fig = real_fig
        self.add_map_calls = []
        self.maps = []

    def add_map(self, **kw):
        self.add_map_calls.append(kw)
        ax = self.fig.add_subplot()
        m = _FakeMap(ax, kw.get("domain"))
        self.maps.append(m)
        return m

    def title(self, t):
        self.fig.suptitle(str(t))

    def save(self, buf):
        self.fig.savefig(buf, format="png")


def _install_real_mpl_fakes(monkeypatch):
    import matplotlib.pyplot as plt

    ekp_mod = types.ModuleType("earthkit.plots")
    ekp_mod._made = []

    class _Fig(_FakeFigure):
        def __init__(self, **kw):
            super().__init__(plt.figure(figsize=(4, 3)))
            ekp_mod._made.append(self)

    ekp_mod.Figure = _Fig
    earthkit_mod = types.ModuleType("earthkit")
    earthkit_mod.plots = ekp_mod

    crs_mod = types.ModuleType("cartopy.crs")

    crs_calls = []
    ekp_mod._crs_calls = crs_calls

    class _PlateCarree:
        def __new__(cls, **kw):
            crs_calls.append(kw)
            return plt.gca().transData

    crs_mod.PlateCarree = _PlateCarree
    cartopy_mod = types.ModuleType("cartopy")
    cartopy_mod.crs = crs_mod

    monkeypatch.setitem(sys.modules, "earthkit", earthkit_mod)
    monkeypatch.setitem(sys.modules, "earthkit.plots", ekp_mod)
    monkeypatch.setitem(sys.modules, "cartopy", cartopy_mod)
    monkeypatch.setitem(sys.modules, "cartopy.crs", crs_mod)
    return ekp_mod


def _scalar_steps():
    lat = np.linspace(-30, 30, 8)
    lon = np.linspace(100, 160, 10)
    a = np.zeros((8, 10))
    a[0, 0] = 1.0
    b = np.ones((8, 10))
    s1 = xr.DataArray(a, coords={"lat": lat, "lon": lon}, name="tas")
    s2 = xr.DataArray(b, coords={"lat": lat, "lon": lon}, name="tas")
    return s1, s2


def _vector_steps():
    lat = np.linspace(-30, 30, 8)
    lon = np.linspace(100, 160, 10)
    u1 = np.ones((8, 10))
    v1 = np.zeros((8, 10))
    u2 = np.full((8, 10), 5.0)
    v2 = np.full((8, 10), 5.0)
    s1 = xr.DataArray(
        np.stack([u1, v1]), coords={"uv": [0, 1], "lat": lat, "lon": lon}
    )
    s2 = xr.DataArray(
        np.stack([u2, v2]), coords={"uv": [0, 1], "lat": lat, "lon": lon}
    )
    return s1, s2


def test_contourf_reuse_re_renders_per_frame(monkeypatch):
    ekp = _install_real_mpl_fakes(monkeypatch)
    s1, s2 = _scalar_steps()
    fr = rek.FrameRenderer(s1, kind="contourf", vmin=0.0, vmax=1.0)
    fr2 = rek.FrameRenderer(
        s1, kind="contourf", vmin=0.0, vmax=1.0, domain="Australia"
    )
    assert fr2._fig.add_map_calls == [{"domain": "Australia"}]
    assert all(m.post_domain_writes == [] for m in ekp._made[1].maps)
    p1 = fr.render(s1, title="t0")
    p2 = fr.render(s2, title="t1")
    assert p1[:8] == b"\x89PNG\r\n\x1a\n" and p2[:8] == b"\x89PNG\r\n\x1a\n"
    assert p1 != p2
    fr.close()
    fr2.close()


def test_pcolormesh_reuse_updates_array(monkeypatch):
    _install_real_mpl_fakes(monkeypatch)
    s1, s2 = _scalar_steps()
    with rek.FrameRenderer(s1, kind="pcolormesh", vmin=0.0, vmax=1.0) as fr:
        p1 = fr.render(s1)
        p2 = fr.render(s2)
        assert p1 != p2


def test_quiver_reuse_fixed_scale(monkeypatch):
    _install_real_mpl_fakes(monkeypatch)
    s1, s2 = _vector_steps()
    with rek.FrameRenderer(s1, kind="quiver", vmin=0.0, vmax=8.0) as fr:
        p1 = fr.render(s1)
        assert fr.quiver_scale is not None
        scale0 = fr.quiver_scale
        p2 = fr.render(s2)
        assert p1 != p2
        assert fr.quiver_scale == scale0


def test_barbs_reuse_replaces_artist(monkeypatch):
    _install_real_mpl_fakes(monkeypatch)
    s1, s2 = _vector_steps()
    with rek.FrameRenderer(s1, kind="barbs", vmin=0.0, vmax=8.0) as fr:
        p1 = fr.render(s1)
        p2 = fr.render(s2)
        assert p1 != p2


def test_streamplot_not_reusable():
    s1, _ = _scalar_steps()
    with pytest.raises(ValueError):
        rek.FrameRenderer(s1, kind="streamplot")


def test_close_is_idempotent_and_blocks_render(monkeypatch):
    _install_real_mpl_fakes(monkeypatch)
    import matplotlib.pyplot as plt

    s1, _ = _scalar_steps()
    fr = rek.FrameRenderer(s1, kind="contourf", vmin=0.0, vmax=1.0)
    fignum = fr._fig.fig.number
    fr.close()
    fr.close()
    assert fignum not in plt.get_fignums()
    with pytest.raises(RuntimeError):
        fr.render(s1)


def test_render_frame_parallel_caches_per_signature(monkeypatch):
    ekp = _install_real_mpl_fakes(monkeypatch)
    monkeypatch.setattr(rek, "_PARALLEL_FRAME_CACHE", {"sig": None})
    s1, s2 = _scalar_steps()
    png1, err1 = rek.render_frame_parallel(
        s1, "t0", "contourf", "turbo", None, 0.0, 1.0, None
    )
    assert err1 == "" and png1[:8] == b"\x89PNG\r\n\x1a\n"
    sig, fr = rek._PARALLEL_FRAME_CACHE["sig"]
    png2, err2 = rek.render_frame_parallel(
        s2, "t1", "contourf", "turbo", None, 0.0, 1.0, None
    )
    assert err2 == "" and png2 != png1
    assert rek._PARALLEL_FRAME_CACHE["sig"][1] is fr
    png3, err3 = rek.render_frame_parallel(
        s1, "t0", "contourf", "turbo", None, 0.0, 2.0, None
    )
    assert err3 == ""
    assert rek._PARALLEL_FRAME_CACHE["sig"][1] is not fr
    assert fr._closed


def test_render_frame_parallel_error_returns_note(monkeypatch):
    _install_real_mpl_fakes(monkeypatch)
    monkeypatch.setattr(rek, "_PARALLEL_FRAME_CACHE", {"sig": None})
    s1, _ = _scalar_steps()
    bad = s1.expand_dims(time=2)
    png, err = rek.render_frame_parallel(
        bad, "t", "contourf", "turbo", None, 0.0, 1.0, None
    )
    assert png == b""
    assert err.startswith("parallel frame failed")


def test_frames_have_identical_pixel_size(monkeypatch):
    """Fixed-canvas saves: per-frame titles must not change the PNG size — the dashboard's fixed viewport shows a rock-steady image (the real-earthkit path bypasses its tight-cropping save; this pins the FrameRenderer contract)."""
    import struct

    _install_real_mpl_fakes(monkeypatch)
    s1, s2 = _scalar_steps()
    with rek.FrameRenderer(s1, kind="contourf", vmin=0.0, vmax=1.0) as fr:
        p1 = fr.render(s1, title="t0")
        p2 = fr.render(s2, title="wind_speed · 2005-12-01 18:00 · 850 hPa")
        assert struct.unpack(">II", p1[16:24]) == struct.unpack(
            ">II", p2[16:24]
        )


def test_cyclic_lon_closes_global_seams():
    """A 0-360 grid drawn on a Greenwich-centred map shows a blank band at the prime meridian (missing seam cell); the wrap column closes it for ascending, negative-window and descending axes."""
    from xr_diag.plotting.renderer_mpl import cyclic_lon

    lon = np.arange(0.0, 360.0, 5.625)
    f = np.ones((4, lon.size))
    f[:, 0] = 7.0
    lon2, (f2,) = cyclic_lon(lon, (f,))
    assert lon2.size == lon.size + 1
    assert lon2[-1] == 360.0
    assert f2.shape == (4, lon.size + 1)
    assert np.array_equal(f2[:, -1], f[:, 0])

    lon = np.arange(-180.0, 180.0, 2.5)
    lon2, _ = cyclic_lon(lon, (np.zeros((3, lon.size)),))
    assert lon2[-1] == 180.0

    lon = np.arange(354.375, -5.6, -5.625)
    lon2, (f2,) = cyclic_lon(lon, (np.ones((2, lon.size)),))
    assert lon2[-1] == pytest.approx(lon[0] - 360.0)
    assert np.array_equal(f2[:, -1], f2[:, 0])


def test_cyclic_lon_leaves_regional_and_degenerate_axes_alone():
    from xr_diag.plotting.renderer_mpl import cyclic_lon

    lon = np.arange(100.0, 160.0, 1.0)
    f = np.ones((3, lon.size))
    lon2, (f2,) = cyclic_lon(lon, (f,))
    assert lon2.size == lon.size
    assert f2.shape == f.shape

    lon = np.array([0.0, 100.0, 50.0])
    lon2, (f2,) = cyclic_lon(lon, (np.zeros((2, 3)),))
    assert lon2.size == 3
    assert f2.shape == (2, 3)

    lon2, _ = cyclic_lon(np.array([0.0, 5.0]), (np.zeros((2, 2)),))
    assert lon2.size == 2


def test_frame_grid_closes_global_seam():
    nlat, nlon = 5, 32
    lon = np.linspace(0.0, 354.375, nlon)
    lat = np.linspace(-60.0, 60.0, nlat)
    da = xr.DataArray(
        np.arange(nlat * nlon, dtype=float).reshape(nlat, nlon),
        coords={"lat": lat, "lon": lon},
        dims=("lat", "lon"),
        name="t",
    )
    lon2d, lat2d, vals = rek._frame_grid(da, is_vector=False)
    assert lon2d.shape == (nlat, nlon + 1)
    assert lon2d[0, -1] == 360.0
    assert np.array_equal(vals[:, -1], vals[:, 0])

    uv = xr.DataArray(
        np.stack([np.ones((nlat, nlon)), np.zeros((nlat, nlon))]),
        coords={"uv": [0, 1], "lat": lat, "lon": lon},
        dims=("uv", "lat", "lon"),
    )
    lon2d, lat2d, ua, va, mag = rek._frame_grid(uv, is_vector=True)
    assert lon2d.shape == (nlat, nlon + 1)
    assert ua.shape == (nlat, nlon + 1)
    assert mag.shape == (nlat, nlon + 1)


def test_title_is_always_single_line():
    """earthkit Map.title defaults to wrap=True — long per-frame captions grew a second line and squeezed the map axes; the ladder pins wrap=False (+ compact fontsize) and degrades gracefully."""
    calls = []

    class _Ok:
        def title(self, t, **kw):
            calls.append(kw)

    rek._title(_Ok(), "x")
    assert calls == [{"wrap": False, "fontsize": 11}]

    rek._title(_Ok(), None)
    assert len(calls) == 1

    class _Bare:
        def title(self, t):
            calls.append("bare")

    rek._title(_Bare(), "x")
    assert calls[-1] == "bare"

    class _Boom:
        def title(self, t, **kw):
            raise RuntimeError("schema")

    rek._title(_Boom(), "x")


def test_animate_writes_frames_to_tmpdir_not_outdir(monkeypatch, tmp_path):
    """The per-frame PNGs are GIF-assembly INTERMEDIATES: they render under the system temp dir ($TMPDIR) and are removed once the GIF is assembled — only the GIF lands in the requested outdir, so the project tree stays clean on HPC allocations."""
    import glob
    import os
    import tempfile

    import matplotlib.pyplot as plt

    ekp = _install_real_mpl_fakes(monkeypatch)

    saved = {}

    class _Batch:
        def __init__(self, m):
            self.m = m

        def contourf(self, src, **kw):
            pass

        def coastlines(self):
            pass

        def legend(self):
            pass

        def title(self, t, **kw):
            pass

        def save(self, template, dpi=120):
            saved["template"] = template
            for i in range(2):
                fig = plt.figure()
                fig.savefig(f"{template}_{i:04d}.png", dpi=dpi)
                plt.close(fig)

    frames_mod = types.ModuleType("earthkit.plots.frames")
    frames_mod.Batch = _Batch
    frames_mod.Browser = _Batch
    monkeypatch.setitem(sys.modules, "earthkit.plots.frames", frames_mod)
    ekp.frames = frames_mod

    da = xr.DataArray(
        np.random.default_rng(0).random((2, 4, 5)),
        coords={
            "time": [
                np.datetime64("2020-01-01"),
                np.datetime64("2020-01-02"),
            ],
            "lat": np.linspace(-30, 30, 4),
            "lon": np.linspace(100, 160, 5),
        },
        dims=("time", "lat", "lon"),
        name="tas",
    )
    outdir = str(tmp_path / "anim")
    res = rek.animate(da, outdir=outdir, basename="frame", title="demo")
    frame_dir = os.path.dirname(saved["template"])
    assert os.path.dirname(frame_dir) == tempfile.gettempdir()
    assert not os.path.exists(frame_dir)
    assert os.path.exists(res["gif"])
    assert os.path.dirname(res["gif"]) == outdir
    assert len(res["paths"]) == 2
    assert not glob.glob(os.path.join(outdir, "frame_*.png"))


def test_renderer_mpl_scalar_applies_cyclic_wrap(monkeypatch):
    import matplotlib.pyplot as plt

    from xr_diag.plotting import renderer_mpl

    def fake_new_axes(data):
        fig = plt.figure()
        return fig, fig.add_subplot(), False, None

    monkeypatch.setattr(renderer_mpl, "_new_axes", fake_new_axes)
    nlat, nlon = 4, 32
    lon = np.linspace(0.0, 354.375, nlon)
    lat = np.linspace(-30.0, 30.0, nlat)
    da = xr.DataArray(
        np.arange(nlat * nlon, dtype=float).reshape(nlat, nlon),
        coords={"lat": lat, "lon": lon},
        dims=("lat", "lon"),
        name="t",
    )
    fig = renderer_mpl.plot_scalar(da, kind="pcolormesh")
    mesh = fig.axes[0].collections[0]
    assert mesh.get_array().size == nlat * (nlon + 1)
    plt.close(fig)


def test_renderer_mpl_vector_applies_cyclic_wrap(monkeypatch):
    import matplotlib.pyplot as plt

    from xr_diag.plotting import renderer_mpl

    def fake_new_axes(data):
        fig = plt.figure()
        return fig, fig.add_subplot(), False, None

    monkeypatch.setattr(renderer_mpl, "_new_axes", fake_new_axes)
    nlat, nlon = 4, 32
    lon = np.linspace(0.0, 354.375, nlon)
    lat = np.linspace(-30.0, 30.0, nlat)
    uv = xr.DataArray(
        np.stack([np.ones((nlat, nlon)), np.zeros((nlat, nlon))]),
        coords={"uv": [0, 1], "lat": lat, "lon": lon},
        dims=("uv", "lat", "lon"),
    )
    fig = renderer_mpl.plot_vector(uv, kind="quiver")
    import matplotlib.quiver

    q = [
        c
        for c in fig.axes[0].get_children()
        if isinstance(c, matplotlib.quiver.Quiver)
    ][0]
    assert q.XY[:, 0].max() == 360.0
    plt.close(fig)


def _barra2_style_field(nlat=6, nlon=12, with_uv=False):
    """A regional field on an AUST-04-like axis 88-208E: contiguous in native 0-360 coordinates, but crossing 180 it wraps on a Greenwich-centred map."""
    lat = np.linspace(-45.0, -8.0, nlat)
    lon = np.linspace(88.0, 208.0, nlon)
    if with_uv:
        return xr.DataArray(
            np.stack([np.ones((nlat, nlon)), np.zeros((nlat, nlon))]),
            coords={"uv": [0, 1], "lat": lat, "lon": lon},
            dims=("uv", "lat", "lon"),
        )
    return xr.DataArray(
        np.random.rand(nlat, nlon), coords={"lat": lat, "lon": lon}, name="t"
    )


def test_dateline_centre_detects_regional_antimeridian_axes():
    """The antimeridian re-centre decision: ONLY monotone regional axes that cross 180 (like AUST-04's 88-208E) get a central meridian — global axes stay Greenwich (cyclic_lon + wrap handle those), in-window and single-block axes never wrap, fragmented axes are out of scope."""
    from xr_diag.plotting.renderer_mpl import dateline_centre

    assert dateline_centre(np.linspace(88.0, 208.0, 13)) == 148.0
    assert dateline_centre(np.linspace(208.0, 88.0, 13)) == 148.0
    assert dateline_centre(np.array([88.0, 208.0])) == 148.0
    assert dateline_centre(np.linspace(100.0, 160.0, 7)) is None
    assert dateline_centre(np.linspace(0.0, 359.9, 144)) is None
    assert dateline_centre(np.linspace(-180.0, 180.0, 145)) is None
    assert dateline_centre(np.linspace(185.0, 250.0, 6)) is None
    assert (
        dateline_centre(np.array([170.0, 175.0, -175.0, -170.0])) is None
    )
    assert dateline_centre(np.linspace(88.0, 180.0, 5)) is None
    assert dateline_centre(np.array([[88.0, 150.0], [160.0, 208.0]])) is None
    assert dateline_centre(np.array([150.0])) is None
    assert dateline_centre(np.array([])) is None


def test_new_axes_recentres_projection_and_hands_out_transform(monkeypatch):
    """renderer_mpl._new_axes: a dateline-crossing field gets a PlateCarree re-centred on the data's central meridian, and EVERY geo field gets the geographic source CRS back so the artists can draw in native coordinates (transform=) — without it a re-centred map would read native longitudes as projection offsets."""
    from xr_diag.plotting import renderer_mpl

    crs_calls = []

    class _PlateCarree:
        def __init__(self, **kw):
            crs_calls.append(kw)

    crs_mod = types.ModuleType("cartopy.crs")
    crs_mod.PlateCarree = _PlateCarree
    cartopy_mod = types.ModuleType("cartopy")
    cartopy_mod.crs = crs_mod
    monkeypatch.setitem(sys.modules, "cartopy", cartopy_mod)
    monkeypatch.setitem(sys.modules, "cartopy.crs", crs_mod)

    class _FakePlt:
        def __init__(self):
            self.axes_projections = []
            self.subplots_calls = 0

        def figure(self):
            return object()

        def axes(self, projection=None):
            self.axes_projections.append(projection)
            return object()

        def subplots(self):
            self.subplots_calls += 1
            return object(), object()

    fake_plt = _FakePlt()
    monkeypatch.setattr(renderer_mpl, "plt", fake_plt)

    da = _barra2_style_field()
    _, _, projected, transform = renderer_mpl._new_axes(da)
    assert projected is True and isinstance(transform, _PlateCarree)
    assert crs_calls == [{"central_longitude": 148.0}, {}]
    assert isinstance(fake_plt.axes_projections[0], _PlateCarree)

    crs_calls.clear()
    lat = np.linspace(-30.0, 30.0, 4)
    lon = np.linspace(100.0, 160.0, 8)
    da_in_window = xr.DataArray(
        np.zeros((4, 8)), coords={"lat": lat, "lon": lon}
    )
    _, _, projected, transform = renderer_mpl._new_axes(da_in_window)
    assert projected is True and isinstance(transform, _PlateCarree)
    assert crs_calls == [{}, {}]

    plain = xr.DataArray(np.zeros((4, 8)), dims=("y", "x"))
    _, _, projected, transform = renderer_mpl._new_axes(plain)
    assert projected is False and transform is None
    assert fake_plt.subplots_calls == 1


def test_renderer_mpl_artists_draw_in_geo_coordinates(monkeypatch):
    """plot_scalar/plot_vector forward the geographic transform from _new_axes to every artist; non-geo fields (transform None) stay bare so plain axes paths are untouched."""
    from xr_diag.plotting import renderer_mpl

    recorded = []

    class _RecAx:
        def pcolormesh(self, *a, **kw):
            recorded.append(("pcolormesh", kw))

        def contour(self, *a, **kw):
            recorded.append(("contour", kw))

        def contourf(self, *a, **kw):
            recorded.append(("contourf", kw))

        def quiver(self, *a, **kw):
            recorded.append(("quiver", kw))

        def coastlines(self):
            pass

        def gridlines(self):
            pass

        def set_title(self, t):
            pass

    class _RecFig:
        def colorbar(self, *a, **kw):
            return None

    def _axes_with(transform):
        def fake_new_axes(data):
            return _RecFig(), _RecAx(), False, transform

        return fake_new_axes

    lat = np.linspace(-30.0, 30.0, 4)
    lon = np.linspace(100.0, 160.0, 8)
    da = xr.DataArray(
        np.zeros((4, 8)), coords={"lat": lat, "lon": lon}, name="t"
    )
    monkeypatch.setattr(renderer_mpl, "_new_axes", _axes_with("GEO-CRS"))
    renderer_mpl.plot_scalar(da, kind="pcolormesh")
    renderer_mpl.plot_scalar(da, kind="contourf")
    uv = xr.DataArray(
        np.stack([np.ones((4, 8)), np.zeros((4, 8))]),
        coords={"uv": [0, 1], "lat": lat, "lon": lon},
        dims=("uv", "lat", "lon"),
    )
    renderer_mpl.plot_vector(uv, kind="quiver")
    assert [name for name, _ in recorded] == [
        "pcolormesh",
        "contourf",
        "quiver",
    ]
    assert all(kw["transform"] == "GEO-CRS" for _, kw in recorded)

    recorded.clear()
    monkeypatch.setattr(renderer_mpl, "_new_axes", _axes_with(None))
    renderer_mpl.plot_scalar(da, kind="contourf")
    assert "transform" not in recorded[0][1]


def test_earthkit_direct_draw_recentres_dateline_maps(monkeypatch):
    """_scalar_fixed/_vector_colored: the AUTO view of a dateline-crossing field is built on a map re-centred at the data's central meridian (add_map(crs=...)); in-window fields and NAMED domains keep the stock Greenwich projection (a named region is the user's explicit view)."""
    ekp = _install_real_mpl_fakes(monkeypatch)

    da = _barra2_style_field()
    rek._scalar_fixed(da, method="contourf", vmin=0.0, vmax=1.0)
    fig = ekp._made[-1]
    assert "crs" in fig.add_map_calls[0]
    assert {"central_longitude": 148.0} in ekp._crs_calls

    ekp._crs_calls.clear()
    uv = _barra2_style_field(with_uv=True)
    rek._vector_colored(uv.isel(uv=0), uv.isel(uv=1), method="quiver")
    assert "crs" in ekp._made[-1].add_map_calls[0]
    assert {"central_longitude": 148.0} in ekp._crs_calls

    ekp._crs_calls.clear()
    lat = np.linspace(-30.0, 30.0, 4)
    lon = np.linspace(100.0, 160.0, 8)
    da_in = xr.DataArray(
        np.zeros((4, 8)), coords={"lat": lat, "lon": lon}, name="t"
    )
    rek._scalar_fixed(da_in, method="contourf", vmin=0.0, vmax=1.0)
    assert ekp._made[-1].add_map_calls == [{}]
    assert all("central_longitude" not in c for c in ekp._crs_calls)

    ekp._crs_calls.clear()
    rek._scalar_fixed(
        _barra2_style_field(),
        method="contourf",
        vmin=0.0,
        vmax=1.0,
        domain="Australia",
    )
    assert ekp._made[-1].add_map_calls == [{"domain": "Australia"}]
    assert all("central_longitude" not in c for c in ekp._crs_calls)


def test_frame_renderer_and_animate_recentre_dateline_maps(monkeypatch):
    """The figure-reuse engine and the animate path build their map from the SAMPLE/source field's axis, so a dateline-crossing animation is re-centred from its very first frame."""
    ekp = _install_real_mpl_fakes(monkeypatch)

    s1 = _barra2_style_field()
    with rek.FrameRenderer(s1, kind="contourf", vmin=0.0, vmax=1.0) as fr:
        assert "crs" in fr._fig.add_map_calls[0]
        assert {"central_longitude": 148.0} in ekp._crs_calls

    class _Batch:
        def __init__(self, m):
            self.m = m

        def contourf(self, src, **kw):
            pass

        def coastlines(self):
            pass

        def legend(self):
            pass

        def title(self, t, **kw):
            pass

    frames_mod = types.ModuleType("earthkit.plots.frames")
    frames_mod.Batch = _Batch
    frames_mod.Browser = _Batch
    monkeypatch.setitem(sys.modules, "earthkit.plots.frames", frames_mod)
    ekp.frames = frames_mod

    steps = _barra2_style_field().expand_dims(time=2)
    ekp._crs_calls.clear()
    rek.animate(steps, interactive=True)
    assert "crs" in ekp._made[-1].add_map_calls[0]
    assert {"central_longitude": 148.0} in ekp._crs_calls


def test_quickplot_recentres_auto_dateline_maps(monkeypatch):
    """The unpinned quickplot path forwards crs= to ekp.plot (which routes it into add_map) on the AUTO view of a crossing field; named domains never see the kwarg (older earthkit without it stays safe)."""
    ekp = _install_real_mpl_fakes(monkeypatch)
    recorded = []
    ekp.quickplot = lambda *a, **kw: recorded.append(kw) or object()

    rek.plot(_barra2_style_field(), kind="contourf")
    assert "crs" in recorded[0]

    recorded.clear()
    rek.plot(_barra2_style_field(), kind="contourf", domain="Australia")
    assert recorded and "crs" not in recorded[0]

    recorded.clear()
    lat = np.linspace(-30.0, 30.0, 4)
    lon = np.linspace(100.0, 160.0, 8)
    da_in = xr.DataArray(
        np.zeros((4, 8)), coords={"lat": lat, "lon": lon}, name="t"
    )
    rek.plot(da_in, kind="contourf")
    assert recorded and "crs" not in recorded[0]
