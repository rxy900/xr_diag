"""Regression tests for the earthkit renderer's domain handling."""

import sys
import types

import numpy as np
import pytest

xr = pytest.importorskip("xarray")

from xr_diag.plotting import renderer_earthkit  # noqa


class _RecordingAx:
    def __init__(self):
        self.calls = []

    def _record(self, name, kwargs):
        self.calls.append((name, kwargs))
        return ("mappable",)

    def quiver(self, *a, **kw):
        return self._record("quiver", kw)

    def barbs(self, *a, **kw):
        return self._record("barbs", kw)

    def contourf(self, *a, **kw):
        return self._record("contourf", kw)

    def contour(self, *a, **kw):
        return self._record("contour", kw)

    def pcolormesh(self, *a, **kw):
        return self._record("pcolormesh", kw)


class _RecordingMap:
    """Fake Map: records any POST-construction domain assignment (the bug)."""

    def __init__(self, domain=None):
        self._domain = domain
        self.post_domain_writes = []
        self.current_ax = _RecordingAx()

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


class _RecordingFigure:
    def __init__(self, fail_domain=False):
        self.add_map_calls = []
        self.maps = []
        self._fail_domain = fail_domain
        self.fig = types.SimpleNamespace(
            colorbar=lambda *a, **kw: types.SimpleNamespace(
                ax=types.SimpleNamespace(tick_params=lambda **kw2: None)
            )
        )
        self.titles = []

    def add_map(self, **kw):
        self.add_map_calls.append(kw)
        if self._fail_domain and kw.get("domain"):
            raise RuntimeError("cannot resolve domain")
        m = _RecordingMap(kw.get("domain"))
        self.maps.append(m)
        return m

    def title(self, t):
        self.titles.append(t)


def _install_fakes(monkeypatch, fail_domain=False):
    ekp_mod = types.ModuleType("earthkit.plots")

    class _Fig(_RecordingFigure):
        def __init__(self, **kw):
            super().__init__(fail_domain=fail_domain)

    ekp_mod.Figure = _Fig
    earthkit_mod = types.ModuleType("earthkit")
    earthkit_mod.plots = ekp_mod

    crs_mod = types.ModuleType("cartopy.crs")

    class _PlateCarree:
        pass

    crs_mod.PlateCarree = _PlateCarree
    cartopy_mod = types.ModuleType("cartopy")
    cartopy_mod.crs = crs_mod

    monkeypatch.setitem(sys.modules, "earthkit", earthkit_mod)
    monkeypatch.setitem(sys.modules, "earthkit.plots", ekp_mod)
    monkeypatch.setitem(sys.modules, "cartopy", cartopy_mod)
    monkeypatch.setitem(sys.modules, "cartopy.crs", crs_mod)


def _uv_pair():
    lat = np.linspace(-30, 30, 7)
    lon = np.linspace(100, 160, 9)
    shape = (lat.size, lon.size)
    u = xr.DataArray(
        np.random.rand(*shape), coords={"lat": lat, "lon": lon}, name="u"
    )
    v = xr.DataArray(
        np.random.rand(*shape), coords={"lat": lat, "lon": lon}, name="v"
    )
    return u, v


def _scalar():
    lat = np.linspace(-30, 30, 7)
    lon = np.linspace(100, 160, 9)
    return xr.DataArray(
        np.random.rand(lat.size, lon.size),
        coords={"lat": lat, "lon": lon},
        name="tas",
    )


def test_vector_colored_resolves_domain_at_construction(monkeypatch):
    _install_fakes(monkeypatch)
    u, v = _uv_pair()
    fig = renderer_earthkit._vector_colored(u, v, domain="Australia")
    assert fig.add_map_calls == [{"domain": "Australia"}]
    assert all(m.post_domain_writes == [] for m in fig.maps)
    name, kw = fig.maps[0].current_ax.calls[0]
    assert name == "quiver"
    assert kw["vmin"] is None and kw["vmax"] is None


def test_vector_colored_auto_region_omits_domain(monkeypatch):
    _install_fakes(monkeypatch)
    u, v = _uv_pair()
    fig = renderer_earthkit._vector_colored(u, v, domain=None)
    assert fig.add_map_calls == [{}]


def test_vector_colored_forwards_pinned_range(monkeypatch):
    _install_fakes(monkeypatch)
    u, v = _uv_pair()
    fig = renderer_earthkit._vector_colored(
        u, v, domain=None, vmin=1.5, vmax=9.5
    )
    _, kw = fig.maps[0].current_ax.calls[0]
    assert kw["vmin"] == 1.5 and kw["vmax"] == 9.5


def test_scalar_fixed_resolves_domain_at_construction(monkeypatch):
    _install_fakes(monkeypatch)
    fig = renderer_earthkit._scalar_fixed(
        _scalar(), vmin=0.0, vmax=1.0, domain="Asia"
    )
    assert fig.add_map_calls == [{"domain": "Asia"}]
    assert all(m.post_domain_writes == [] for m in fig.maps)
    name, kw = fig.maps[0].current_ax.calls[0]
    assert name == "contourf"
    assert len(kw["levels"]) == 21


def test_unresolvable_domain_degrades_to_full_extent(monkeypatch):
    """If Domain.from_string cannot resolve the name, the renderer must still produce a map (plain full-extent) instead of crashing."""
    _install_fakes(monkeypatch, fail_domain=True)
    u, v = _uv_pair()
    fig = renderer_earthkit._vector_colored(u, v, domain="NotARegion")
    assert fig.add_map_calls == [{"domain": "NotARegion"}, {}]
    assert all(m.post_domain_writes == [] for m in fig.maps)


def test_add_map_helper_contract(monkeypatch):
    """_add_map: None/empty domain -> plain add_map(); a domain string is forwarded verbatim for constructor-side resolution."""
    _install_fakes(monkeypatch)
    fig = renderer_earthkit._ekp().Figure(rows=1, columns=1)
    m = renderer_earthkit._add_map(fig, None)
    assert fig.add_map_calls == [{}] and m is fig.maps[0]
    m2 = renderer_earthkit._add_map(fig, "Europe")
    assert fig.add_map_calls[-1] == {"domain": "Europe"} and m2 is fig.maps[1]
