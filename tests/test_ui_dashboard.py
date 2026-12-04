import math
import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest

import xr_diag.ui_dashboard as uix
from xr_diag.datasets import demo_dataset
from xr_diag.ui_dashboard import MapStatsDashboard, compute_stats

FAKE_PNG = b"\x89PNG\r\n\x1a\nfake-dashboard-map-bytes"


@pytest.fixture(autouse=True)
def _plain_render_path(monkeypatch):
    """The session-mechanics tests fake the plain ``_map_png`` seam; on hosts with cartopy/earthkit the figure-reuse engine would take over and bypass it (observed on GADI: 8 failures, empty capture lists)."""

    def _no_engine(*a, **kw):
        raise RuntimeError("no figure-reuse engine (autouse default)")

    monkeypatch.setattr(uix, "_frame_renderer", _no_engine)


def _fake_map_factory(captured):
    def _fake_map(data, kind, title, cmap, domain, vmin=None, vmax=None):
        captured["kind"] = kind
        captured["title"] = title
        captured["cmap"] = cmap
        captured["domain"] = domain
        captured["vmin"] = vmin
        captured["vmax"] = vmax
        captured["dims"] = tuple(data.dims)
        return FAKE_PNG, ""

    return _fake_map


def test_compute_stats_basic():
    vals = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    st = compute_stats(vals)
    assert st["n_total"] == 5
    assert st["n_valid"] == 4
    assert math.isclose(st["nan_pct"], 20.0)
    assert st["min"] == 1.0
    assert st["max"] == 4.0
    assert math.isclose(st["mean"], 2.5)
    assert math.isclose(st["median"], 2.5)
    assert math.isclose(st["std"], np.std([1.0, 2.0, 3.0, 4.0]))
    assert math.isclose(st["range"], 3.0)
    assert st["p10"] <= st["p90"]


def test_compute_stats_all_nan():
    st = compute_stats(np.array([np.nan, np.nan]))
    assert st["n_valid"] == 0
    for k in ("min", "max", "mean", "median", "std", "p10", "p90", "range"):
        assert st[k] is None


def test_dashboard_builds_widgets_without_computing():
    dash = MapStatsDashboard(demo_dataset())
    for attr in (
        "product_w",
        "kind_w",
        "cmap_w",
        "region_w",
        "time_w",
        "level_w",
        "auto_w",
        "btn",
        "stop_btn",
        "map_img",
        "stats_html",
        "hist_img",
        "zonal_img",
        "status_html",
        "prog_bar",
        "banner_html",
        "play_row",
        "para_w",
    ):
        assert getattr(dash, attr) is not None
    assert "wind_speed" in list(dash.product_w.options)
    assert "Europe" in list(dash.region_w.options)
    assert dash.para_w.value is True
    assert dash._cache is None
    assert dash.stop_btn.disabled is True
    assert len(dash.kind_w.options) >= 1
    assert dash.map_img.value == b""


def test_refresh_renders_map_and_stats(monkeypatch):
    captured = {}
    monkeypatch.setattr(uix, "_map_png", _fake_map_factory(captured))
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    assert dash.map_img.value == FAKE_PNG
    assert captured["kind"] == "contourf"
    assert captured["cmap"] == "turbo"
    assert captured["domain"] is None
    assert dash.stats_html.value.count('class="xrdb-stat"') == 10
    assert "wind_speed" in dash.stats_html.value
    assert bytes(dash.hist_img.value).startswith(b"\x89PNG")
    assert bytes(dash.zonal_img.value).startswith(b"\x89PNG")
    assert "time: step 0" in dash.slice_html.value
    assert "level: 850 hPa" in dash.slice_html.value
    assert "xrdb-status-error" not in dash.status_html.value


def test_level_defaults_to_nearest_850hpa(monkeypatch):
    monkeypatch.setattr(uix, "_map_png", _fake_map_factory({}))
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    assert dash.level_w.options[0] == ("850 hPa", 0)
    assert dash.level_w.options[1][0] == "500 hPa"
    assert dash.level_w.value == 0
    assert dash.time_w.options == (("step 0", 0), ("step 1", 1))


def test_product_computed_once_then_re_sliced(monkeypatch):
    monkeypatch.setattr(uix, "_map_png", _fake_map_factory({}))
    dash = MapStatsDashboard(demo_dataset())
    calls = []
    orig = dash.insp.compute

    def counting(pid, **kw):
        calls.append(pid)
        return orig(pid, **kw)

    monkeypatch.setattr(dash.insp, "compute", counting)
    dash.product_w.value = "wind_speed"
    assert len(calls) == 1
    dash.time_w.value = 1
    dash.level_w.value = 1
    dash.kind_w.value = "pcolormesh"
    dash.cmap_w.value = "plasma"
    dash.region_w.value = "Europe"
    assert len(calls) == 1
    assert dash.map_img.value == FAKE_PNG
    assert "time: step 1" in dash.slice_html.value
    assert "level: 500 hPa" in dash.slice_html.value


def test_cmap_and_region_forwarded_to_map(monkeypatch):
    captured = {}
    monkeypatch.setattr(uix, "_map_png", _fake_map_factory(captured))
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    dash.cmap_w.value = "cividis"
    dash.region_w.value = "Asia"
    assert captured["cmap"] == "cividis"
    assert captured["domain"] == "Asia"
    assert dash.map_note_html.value == ""


def test_lon_overlap_wrap_aware():
    assert uix._lon_overlaps(100, 160, 25, 180)
    assert not uix._lon_overlaps(100, 160, -30, 60)
    assert uix._lon_overlaps(0, 354.375, -130, -60)
    assert not uix._lon_overlaps(0, 60, -130, -60)
    assert uix._lon_overlaps(56, 58, 60, 180)
    assert not uix._lon_overlaps(0, 40, 60, 180)


def test_bboxes_disjoint_lat_and_wrap():
    demo = (100.0, 160.0, -30.0, 30.0)
    assert uix._bboxes_disjoint(demo, uix._DOMAIN_BBOX["Europe"])
    assert uix._bboxes_disjoint(
        demo, uix._DOMAIN_BBOX["Contiguous United States"]
    )
    assert not uix._bboxes_disjoint(demo, uix._DOMAIN_BBOX["Asia"])
    assert not uix._bboxes_disjoint(demo, uix._DOMAIN_BBOX["Global"])
    assert not uix._bboxes_disjoint(demo, uix._DOMAIN_BBOX["Oceania"])
    globalish = (0.0, 354.375, -90.0, 90.0)
    assert not uix._bboxes_disjoint(globalish, uix._DOMAIN_BBOX["Europe"])


def test_region_without_data_falls_back_with_note(monkeypatch):
    captured = {}
    monkeypatch.setattr(uix, "_map_png", _fake_map_factory(captured))
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    dash.region_w.value = "Europe"
    assert captured["domain"] is None
    assert "no overlap" in dash.map_note_html.value
    assert "Europe" in dash.map_note_html.value
    assert dash.map_img.value == FAKE_PNG
    dash.region_w.value = "Auto (full extent)"
    assert dash.map_note_html.value == ""
    dash.product_w.value = "wind_vector"
    dash.region_w.value = "Europe"
    assert captured["domain"] is None
    assert "no overlap" in dash.map_note_html.value
    assert "uv" in captured["dims"]


def test_vector_stats_are_magnitude_and_kind_promoted(monkeypatch):
    captured = {}
    monkeypatch.setattr(uix, "_map_png", _fake_map_factory(captured))
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_vector"
    assert "uv" in captured["dims"]
    dash.kind_w.options = ["contourf", "quiver"]
    dash.kind_w.value = "contourf"
    assert captured["kind"] == "quiver"
    assert "magnitude" in dash.stats_html.value
    assert bytes(dash.hist_img.value).startswith(b"\x89PNG")


def test_range_badge_from_recipe_catalogue(monkeypatch):
    monkeypatch.setattr(uix, "_map_png", _fake_map_factory({}))
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    assert "within declared range [0, 150]" in dash.stats_html.value
    assert "this slice exceeds" not in dash.stats_html.value


def test_stats_survive_map_render_failure(monkeypatch):
    def _boom(data, kind, title, cmap, domain, vmin=None, vmax=None):
        raise RuntimeError("no renderer on this machine")

    monkeypatch.setattr(uix, "_map_png", _boom)
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    assert dash.map_img.value == b""
    assert "map render failed" in dash.map_err_html.value
    assert "no renderer on this machine" in dash.map_err_html.value
    assert dash.stats_html.value.count('class="xrdb-stat"') == 10
    assert bytes(dash.hist_img.value).startswith(b"\x89PNG")
    assert "xrdb-status-error" not in dash.status_html.value


def test_compute_failure_reports_status(monkeypatch):
    monkeypatch.setattr(uix, "_map_png", _fake_map_factory({}))

    def _fail(pid, **kw):
        raise ValueError("recipe exploded")

    dash = MapStatsDashboard(demo_dataset())
    monkeypatch.setattr(dash.insp, "compute", _fail)
    dash._refresh()
    assert "compute failed: recipe exploded" in dash.status_html.value
    assert "xrdb-status-error" in dash.status_html.value


def test_map_png_raises_when_both_renderers_unavailable(monkeypatch):
    for mod in (
        "earthkit",
        "earthkit.plots",
        "cartopy",
        "cartopy.crs",
        "cartopy.feature",
    ):
        monkeypatch.setitem(sys.modules, mod, None)
    ds = demo_dataset()
    field = ds["u"].isel(time=0, plev=0)
    try:
        uix._map_png(
            field, kind="contourf", title="t", cmap="turbo", domain=None
        )
        raised = False
    except RuntimeError as exc:
        raised = True
        assert "earthkit" in str(exc)
    assert raised


def test_display_builds_three_panes():
    from ipywidgets import Accordion

    dash = MapStatsDashboard(demo_dataset())
    box = dash.display()
    assert hasattr(box, "children") and len(box.children) == 3
    row = box.children[1]
    assert len(row.children) == 3
    assert isinstance(box.children[2], Accordion)
    assert box.children[2].selected_index is None


def test_info_accordion_is_scroll_capped():
    dash = MapStatsDashboard(demo_dataset())
    acc = dash.info()
    assert acc.selected_index is None
    body = acc.children[0]
    assert body.layout.max_height == "500px"
    assert body.layout.overflow == "hidden auto"
    assert "Detected roles" in body.children[0].value
    assert "Not available" in body.children[0].value


def test_animate_builds_session_and_exports_gif(monkeypatch):
    import os

    calls = []
    gif = {}
    statuses = []
    busy = []

    dash = MapStatsDashboard(demo_dataset())

    def _fake_map(data, kind, title, cmap, domain, vmin=None, vmax=None):
        calls.append(
            {
                "kind": kind,
                "title": title,
                "cmap": cmap,
                "domain": domain,
                "vmin": vmin,
                "vmax": vmax,
                "dims": tuple(data.dims),
            }
        )
        statuses.append(dash.status_html.value)
        busy.append(
            (
                dash.anim_btn.disabled,
                dash.play_w.disabled,
                dash.btn.disabled,
                dash.stop_btn.disabled,
            )
        )
        return FAKE_PNG, ""

    def _fake_save(png_list, path, duration=250):
        gif.update(pngs=list(png_list), path=path, duration=duration)
        return path

    monkeypatch.setattr(uix, "_map_png", _fake_map)
    monkeypatch.setattr(uix, "_save_gif", _fake_save)
    dash.product_w.value = "wind_vector"
    dash.level_w.value = 1
    dash.dur_w.value = 400
    calls.clear()
    statuses.clear()
    busy.clear()
    dash._on_animate(None)

    s = dash._session
    assert s is not None and s["n"] == 2
    assert "1/2" in statuses[0] and "2/2" in statuses[1]
    assert all(a and p and b and not s for a, p, b, s in busy)
    assert dash.anim_btn.disabled is False
    assert dash.btn.disabled is False
    assert dash.stop_btn.disabled is True
    assert dash.play_w.disabled is False
    assert len(calls) == 2
    assert all(c["kind"] == "quiver" for c in calls)
    assert all(c["domain"] is None for c in calls)
    assert calls[0]["title"] == "wind_vector · step 0 · level: 500 hPa"
    assert calls[1]["title"] == "wind_vector · step 1 · level: 500 hPa"
    assert "uv" in calls[0]["dims"] and "plev" not in calls[0]["dims"]
    exp = dash._cache_vrange
    assert all(c["vmin"] == exp[0] and c["vmax"] == exp[1] for c in calls)
    assert dash.map_img.format == "png"
    assert bytes(dash.map_img.value) == FAKE_PNG
    assert "pre-rendered 2 steps" in dash.status_html.value
    assert "s/frame" in dash.status_html.value
    assert "\u25b6" in dash.status_html.value
    assert "xrdb-status-error" not in dash.status_html.value
    assert dash.play_w.disabled is False
    assert s["stats"][0] != s["stats"][1]
    assert bytes(s["ts"][0]).startswith(b"\x89PNG")
    assert gif["pngs"] == s["map"]
    assert gif["path"] == os.path.join(
        "out", "anim", "wind_vector", "frame.gif"
    )
    assert gif["duration"] == 400


def test_animate_failure_resets_busy_state(monkeypatch):
    """A mid-render failure must restore the Animate button, keep ▶ disabled (no session) and surface the error — no stuck busy state."""
    calls = []

    def _flaky_map(data, kind, title, cmap, domain, vmin=None, vmax=None):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("renderer boom")
        return FAKE_PNG, ""

    monkeypatch.setattr(uix, "_map_png", _flaky_map)
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    dash._on_animate(None)
    assert "animate failed" in dash.status_html.value
    assert "renderer boom" in dash.status_html.value
    assert "xrdb-status-error" in dash.status_html.value
    assert dash._session is None
    assert dash.play_w.disabled is True
    assert dash.anim_btn.disabled is False
    assert dash.btn.disabled is False
    assert dash.stop_btn.disabled is True


def _fake_fr_factory():
    """A recording FrameRenderer stand-in: one build per animate probe, per-render PNGs, quiver_scale readable, close() tracked."""
    made = []

    class _FakeFrameRenderer:
        def __init__(
            self,
            sample,
            kind="contourf",
            cmap="turbo",
            domain=None,
            vmin=None,
            vmax=None,
            scale=None,
            title=None,
        ):
            self.renders = []
            self.closed = False
            made.append(self)

        def render(self, step, title=None):
            self.renders.append(title)
            return FAKE_PNG + str(len(self.renders)).encode()

        @property
        def quiver_scale(self):
            return 42.0

        def close(self):
            self.closed = True

    return made, _FakeFrameRenderer


def test_animate_uses_figure_reuse_fast_path(monkeypatch):
    made, fake_fr = _fake_fr_factory()
    monkeypatch.setattr(uix, "_frame_renderer", fake_fr)
    calls = []
    monkeypatch.setattr(
        uix, "_map_png", lambda *a, **kw: calls.append(1) or (FAKE_PNG, "")
    )
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    calls.clear()
    dash._on_animate(None)
    assert len(made) == 1
    assert len(made[0].renders) == 3
    assert made[0].closed is True
    assert calls == []
    assert dash._session["map"] == [FAKE_PNG + b"2", FAKE_PNG + b"3"]
    assert "[frames: figure reuse]" in dash.status_html.value


def test_animate_fast_path_failure_falls_back(monkeypatch):
    def _boom(*a, **kw):
        raise RuntimeError("no earthkit here")

    monkeypatch.setattr(uix, "_frame_renderer", _boom)
    calls = []
    monkeypatch.setattr(
        uix, "_map_png", lambda *a, **kw: calls.append(1) or (FAKE_PNG, "")
    )
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    calls.clear()
    dash._on_animate(None)
    assert dash._session is not None
    assert len(calls) == 2
    assert dash._session["map"] == [FAKE_PNG, FAKE_PNG]


def test_parallel_gate_notes_when_no_client(monkeypatch):
    made, fake_fr = _fake_fr_factory()
    monkeypatch.setattr(uix, "_frame_renderer", fake_fr)
    monkeypatch.setattr(uix, "_map_png", lambda *a, **kw: (FAKE_PNG, ""))
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    monkeypatch.setattr(
        uix,
        "_parallel_client",
        lambda: (None, "no active dask Client — parallel frames need one"),
    )
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    dash.para_w.value = True
    dash._on_animate(None)
    assert len(made) == 1 and len(made[0].renders) == 3
    assert "[frames: figure reuse]" in dash.status_html.value
    assert "[parallel skipped: no active dask Client" in dash.status_html.value


def test_parallel_frames_used_when_client_active(monkeypatch):
    made, fake_fr = _fake_fr_factory()
    monkeypatch.setattr(uix, "_frame_renderer", fake_fr)
    calls = []
    monkeypatch.setattr(
        uix, "_map_png", lambda *a, **kw: calls.append(1) or (FAKE_PNG, "")
    )
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    monkeypatch.setattr(uix, "_parallel_client", lambda: (object(), ""))
    captured = {}

    def _fake_par(
        client,
        field,
        titles,
        kind,
        cmap,
        domain,
        vmin,
        vmax,
        scale,
        progress=None,
        should_stop=None,
    ):
        captured.update(
            kind=kind,
            cmap=cmap,
            domain=domain,
            vmin=vmin,
            vmax=vmax,
            scale=scale,
            n=field.sizes["time"],
            titles=list(titles),
            should_stop=should_stop,
        )
        if progress is not None:
            progress(1, 2)
            captured["status_at_progress"] = dash.status_html.value
        return [(FAKE_PNG + b"p0", ""), (FAKE_PNG + b"p1", "")]

    monkeypatch.setattr(uix, "_parallel_frames", _fake_par)
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    dash.para_w.value = True
    calls.clear()
    dash._on_animate(None)
    assert captured["kind"] == "contourf" and captured["vmin"] is not None
    assert captured["scale"] == 42.0
    assert captured["n"] == 2
    assert callable(captured["should_stop"])
    assert dash._session["map"] == [FAKE_PNG + b"p0", FAKE_PNG + b"p1"]
    assert len(made[0].renders) == 1
    assert calls == []
    assert "[frames: dask cluster]" in dash.status_html.value
    assert "dask cluster 1/2" in captured["status_at_progress"]


def test_parallel_worker_failure_rerenders_serially(monkeypatch):
    made, fake_fr = _fake_fr_factory()
    monkeypatch.setattr(uix, "_frame_renderer", fake_fr)
    monkeypatch.setattr(
        uix, "_map_png", lambda *a, **kw: (FAKE_PNG + b"mp", "")
    )
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    monkeypatch.setattr(uix, "_parallel_client", lambda: (object(), ""))
    monkeypatch.setattr(
        uix,
        "_parallel_frames",
        lambda *a, **kw: [
            (FAKE_PNG + b"p0", ""),
            (b"", "parallel frame failed: RuntimeError: boom"),
        ],
    )
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    dash.para_w.value = True
    dash._on_animate(None)
    assert dash._session["map"][0] == FAKE_PNG + b"p0"
    assert dash._session["map"][1] == FAKE_PNG + b"2"
    assert len(made[0].renders) == 2
    assert any("parallel frame failed" in n for n in dash._session["notes"])
    assert "[frames: dask cluster]" in dash.status_html.value


def test_animate_region_fallback_applies_to_session_frames(monkeypatch):
    captured = []

    def _fake_map(data, kind, title, cmap, domain, vmin=None, vmax=None):
        captured.append(domain)
        return FAKE_PNG, ""

    monkeypatch.setattr(uix, "_map_png", _fake_map)
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    captured.clear()
    dash.region_w.value = "Europe"
    captured.clear()
    dash._on_animate(None)
    assert captured == [None, None]
    assert any("no overlap" in n for n in dash._session["notes"])
    assert "no overlap" in dash.map_note_html.value


def test_session_steps_without_re_render(monkeypatch):
    calls = []

    def _fake_map(data, kind, title, cmap, domain, vmin=None, vmax=None):
        calls.append(1)
        return FAKE_PNG + str(len(calls)).encode(), ""

    monkeypatch.setattr(uix, "_map_png", _fake_map)
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    n_after_render = len(calls)
    dash._on_animate(None)
    assert len(calls) == n_after_render + 2
    assert dash.play_w.disabled is False
    step_assets = list(dash._session["map"])
    assert bytes(dash.map_img.value) == step_assets[0]
    dash.play_w.value = 1
    assert dash.time_w.value == 1
    assert len(calls) == n_after_render + 2
    assert bytes(dash.map_img.value) == step_assets[1]
    assert "session step 2/2" in dash.status_html.value
    dash.time_w.value = 0
    assert len(calls) == n_after_render + 2
    assert bytes(dash.map_img.value) == step_assets[0]
    assert "step 0" in dash.slice_html.value


def test_session_invalidated_by_control_change(monkeypatch):
    calls = []

    def _fake_map(data, kind, title, cmap, domain, vmin=None, vmax=None):
        calls.append(1)
        return FAKE_PNG, ""

    monkeypatch.setattr(uix, "_map_png", _fake_map)
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    dash._on_animate(None)
    assert dash._session is not None
    n = len(calls)
    dash.cmap_w.value = "plasma"
    assert dash._session is None
    assert dash.play_w.disabled is True
    assert len(calls) == n + 1
    assert "xrdb-status-error" not in dash.status_html.value
    dash.time_w.value = 1
    assert len(calls) == n + 2
    dash._on_animate(None)
    assert dash._session is not None
    assert dash.play_w.disabled is False
    dash._on_button(None)
    assert dash._session is None
    assert dash.play_w.disabled is True


def test_save_gif_writes_looping_gif(tmp_path):
    import io

    from PIL import Image as PILImage

    def _png(color):
        buf = io.BytesIO()
        PILImage.new("RGB", (8, 6), color).save(buf, format="PNG")
        return buf.getvalue()

    path = str(tmp_path / "anim" / "frame.gif")
    out = uix._save_gif(
        [_png((255, 0, 0)), _png((0, 255, 0))], path, duration=300
    )
    assert out == path
    with open(path, "rb") as f:
        assert f.read(6) in (b"GIF87a", b"GIF89a")
    img = PILImage.open(path)
    assert getattr(img, "n_frames", 1) == 2


def test_animate_without_time_warns(monkeypatch):
    monkeypatch.setattr(uix, "_map_png", _fake_map_factory({}))
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    dash._cache = dash._cache.isel(time=0)
    dash._on_animate(None)
    assert "fewer than 2 time steps" in dash.status_html.value
    assert "xrdb-status-warn" in dash.status_html.value
    assert dash.map_img.format == "png"


def test_color_range_fixed_per_product(monkeypatch):
    captured = {}
    monkeypatch.setattr(uix, "_map_png", _fake_map_factory(captured))
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    exp_min = float(dash._cache.min())
    exp_max = float(dash._cache.max())
    assert dash._cache_vrange == (exp_min, exp_max)
    assert captured["vmin"] == exp_min
    assert captured["vmax"] == exp_max
    assert "color range" in dash.slice_html.value
    assert "fixed per product" in dash.slice_html.value
    dash.time_w.value = 1
    dash.level_w.value = 1
    dash.cmap_w.value = "plasma"
    dash.region_w.value = "Asia"
    assert captured["vmin"] == exp_min
    assert captured["vmax"] == exp_max
    dash.product_w.value = "potential_temperature"
    exp_min2 = float(dash._cache.min())
    exp_max2 = float(dash._cache.max())
    assert dash._cache_vrange == (exp_min2, exp_max2)
    assert captured["vmin"] == exp_min2


def test_color_range_vector_uses_magnitude(monkeypatch):
    captured = {}
    monkeypatch.setattr(uix, "_map_png", _fake_map_factory(captured))
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_vector"
    u = dash._cache.isel(uv=0).values
    v = dash._cache.isel(uv=1).values
    mag = np.sqrt(u**2 + v**2)
    assert dash._cache_vrange == (float(mag.min()), float(mag.max()))
    assert captured["vmin"] == float(mag.min())
    assert captured["vmax"] == float(mag.max())


def test_color_range_symmetric_for_diverging_cmap(monkeypatch):
    captured = {}
    monkeypatch.setattr(uix, "_map_png", _fake_map_factory(captured))
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_divergence"
    raw = dash._cache_vrange
    assert raw[0] < 0 < raw[1]
    assert dash._color_range() == raw
    dash.cmap_w.value = "RdBu_r"
    v = max(abs(raw[0]), abs(raw[1]))
    assert dash._color_range() == (-v, v)
    assert captured["vmin"] == -v
    assert captured["vmax"] == v
    assert "(fixed per product)" in dash.slice_html.value


def test_color_range_forwarded_to_animation(monkeypatch):
    captured = []

    def _fake_map(data, kind, title, cmap, domain, vmin=None, vmax=None):
        captured.append((vmin, vmax))
        return FAKE_PNG, ""

    monkeypatch.setattr(uix, "_map_png", _fake_map)
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    exp = dash._cache_vrange
    captured.clear()
    dash._on_animate(None)
    assert captured == [exp, exp]


def test_field_range_all_nan_returns_none():
    import xarray as xr

    dash = MapStatsDashboard(demo_dataset())
    nan_field = xr.DataArray(np.full((2, 2), np.nan), dims=("lat", "lon"))
    assert dash._field_range(nan_field) is None
    assert dash._color_range() == (None, None)


def test_map_png_reports_fallback_backend():
    """earthkit failing must NEVER be silent: the mpl fallback renders with an explicit note (this machine has no earthkit, so the fallback path is the real local path; the field carries no lat/lon so mpl needs no cartopy)."""
    from xr_diag.datasets import demo_dataset

    field = demo_dataset()["u"].isel(time=0, plev=0).drop_vars(["lat", "lon"])
    png, note = uix._map_png(
        field,
        kind="contourf",
        title="t",
        cmap="turbo",
        domain=None,
        vmin=0.0,
        vmax=1.0,
    )
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert "FALLBACK" in note
    assert "earthkit" in note


def test_fallback_note_shown_next_to_map(monkeypatch):
    def _fb(data, kind, title, cmap, domain, vmin=None, vmax=None):
        return FAKE_PNG, "rendered with the matplotlib/cartopy FALLBACK (x)"

    monkeypatch.setattr(uix, "_map_png", _fb)
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    assert "FALLBACK" in dash.map_note_html.value
    assert "xrdb-note" in dash.map_note_html.value
    dash.region_w.value = "Europe"
    assert "no overlap" in dash.map_note_html.value
    assert "FALLBACK" in dash.map_note_html.value
    assert dash.map_note_html.value.count("xrdb-note") == 2


def test_session_surfaces_fallback_note(monkeypatch):
    def _fb(data, kind, title, cmap, domain, vmin=None, vmax=None):
        return FAKE_PNG, "rendered with the matplotlib/cartopy FALLBACK (x)"

    monkeypatch.setattr(uix, "_map_png", _fb)
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    dash._on_animate(None)
    assert any("FALLBACK" in n for n in dash._session["notes"])
    assert "FALLBACK" in dash.map_note_html.value
    dash.play_w.value = 1
    assert "FALLBACK" in dash.map_note_html.value


def test_map_png_quarantines_leaked_figures(monkeypatch):
    """A renderer that leaves stray OPEN figures must not leak them into the notebook stdout (the inline backend auto-displays figures still open when a widget callback returns)."""
    import matplotlib.pyplot as plt

    from xr_diag.plotting import renderer_mpl

    def _leaky_plot(data, kind="scalar_field", title=None, **kwargs):
        plt.figure()
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "ok")
        return fig

    monkeypatch.setattr(renderer_mpl, "plot", _leaky_plot)
    from xr_diag.datasets import demo_dataset

    field = demo_dataset()["u"].isel(time=0, plev=0).drop_vars(["lat", "lon"])
    before = set(plt.get_fignums())
    png, note = uix._map_png(
        field, kind="contourf", title="t", cmap="turbo", domain=None
    )
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert set(plt.get_fignums()) == before


def test_time_stats_pinned_to_level(monkeypatch):
    monkeypatch.setattr(uix, "_map_png", _fake_map_factory({}))
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    ts = dash._ts_for_level()
    assert ts is not None and len(ts["mean"]) == dash._cache.sizes["time"]
    assert dash.level_w.value == 0
    step0 = np.asarray(
        dash._cache.isel(time=0, plev=0).values, dtype="float64"
    )
    assert math.isclose(ts["mean"][0], float(step0.mean()), rel_tol=1e-12)
    assert np.all(ts["p10"] <= ts["p90"] + 1e-12)
    dash.level_w.value = 1
    step0_500 = np.asarray(
        dash._cache.isel(time=0, plev=1).values, dtype="float64"
    )
    assert math.isclose(
        dash._ts_for_level()["mean"][0],
        float(step0_500.mean()),
        rel_tol=1e-12,
    )
    dash.product_w.value = "wind_vector"
    lvl = int(dash.level_w.value)
    u = dash._cache.isel(uv=0, time=1, plev=lvl).values
    v = dash._cache.isel(uv=1, time=1, plev=lvl).values
    mag = np.sqrt(u**2 + v**2)
    assert math.isclose(
        dash._ts_for_level()["mean"][1], float(mag.mean()), rel_tol=1e-12
    )


def test_timeseries_card_follows_time(monkeypatch):
    monkeypatch.setattr(uix, "_map_png", _fake_map_factory({}))
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    assert dash.ts_img.layout.display != "none"
    png0 = bytes(dash.ts_img.value)
    assert png0.startswith(b"\x89PNG")
    dash.time_w.value = 1
    assert bytes(dash.ts_img.value) != png0
    dash._cache = dash._cache.isel(time=0)
    dash._refresh()
    assert dash.ts_img.layout.display == "none"
    assert dash.ts_img.value == b""


def test_play_head_drives_time_two_way(monkeypatch):
    captured = {}
    monkeypatch.setattr(uix, "_map_png", _fake_map_factory(captured))
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    assert dash.play_w.disabled is True
    dash._on_animate(None)
    assert dash.play_w.disabled is False
    dash.play_w.value = 1
    assert dash.time_w.value == 1
    assert "time: step 1" in dash.slice_html.value
    dash.time_w.value = 0
    assert dash.play_w.value == 0
    dash.dur_w.value = 500
    assert dash.play_w.interval == 500


def test_play_gated_on_session_lifecycle(monkeypatch):
    monkeypatch.setattr(uix, "_map_png", _fake_map_factory({}))
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    assert dash.play_w.disabled is True
    dash._on_animate(None)
    assert dash.play_w.disabled is False
    dash.product_w.value = "potential_temperature"
    assert dash._session is None
    assert dash.play_w.disabled is True
    dash._on_animate(None)
    assert dash.play_w.disabled is False


def test_panes_balanced_and_stats_compact():
    dash = MapStatsDashboard(demo_dataset())
    assert dash.map_img.layout.height == "560px"
    assert dash.map_img.layout.object_fit == "contain"
    assert isinstance(dash.plots_box, uix.widgets.VBox)
    assert dash.plots_box.children == (
        dash.hist_img,
        dash.zonal_img,
        dash.ts_img,
    )
    for img in (dash.hist_img, dash.zonal_img, dash.ts_img):
        assert img.layout.height == "195px"
        assert img.layout.width == "100%"
        assert img.layout.object_fit == "contain"
    stats = dash.stats_pane()
    assert list(stats.children) == [dash.stats_acc, dash.plots_box]
    assert dash.stats_acc.children == (dash.stats_html,)
    assert dash.stats_acc.selected_index == 0
    assert stats.layout.max_height == "640px"
    assert stats.layout.overflow == "hidden auto"
    assert stats.layout.flex == "1 1 auto"
    assert dash.map_pane().layout.flex == "1 1 auto"


def test_stats_values_full_and_collapsible(monkeypatch):
    """(a) every statistic prints IN FULL — the old 5-column tile grid CSS-ellipsised long values, counts went through the float formatter (32768 -> '3.277e+04') — pairs never clip, counts get thousands separators, nan % two decimals; (b) the values card is COLLAPSIBLE: auto-collapsed once on the first display (charts get the pane), the bar carries product + range verdict, and the user's open/closed choice survives later per-step HTML flips."""
    st = uix.compute_stats(
        np.concatenate(
            [np.full(1200, 273.15), np.full(300, np.nan), [1.2345e-8, 305.7]]
        )
    )
    html = uix._stats_values_html(st)
    assert html.count('class="xrdb-stat"') == 10
    assert "1,202" in html
    assert "19.97%" in html
    assert "273.15" in html
    assert "1.2345e-08" in html
    assert "305.7" in html
    assert "xrdb-tile" not in html

    monkeypatch.setattr(uix, "_map_png", _fake_map_factory({}))
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    assert dash.stats_acc.selected_index is None
    bar = dash.stats_acc.titles[0]
    assert "wind_speed" in bar and "·" in bar
    dash.stats_acc.selected_index = 0
    dash._on_animate(None)
    assert dash._session is not None
    dash._serve_from_session(1)
    dash._serve_from_session(0)
    assert dash.stats_acc.selected_index == 0
    assert "wind_speed" in dash.stats_acc.titles[0]
    assert dash.stats_html.value.count('class="xrdb-stat"') == 10


def test_region_subset_and_regional_statistics(monkeypatch):
    """A selected region masks EVERY statistic to the region's box (the map and the numbers describe the same view)."""
    import xarray as xr

    monkeypatch.setattr(
        uix, "_EK_BBOX", {"Asia": None, "Ireland": None, "Europe": None}
    )

    lat = np.linspace(-30.0, 30.0, 13)
    lon = np.linspace(100.0, 160.0, 13)
    da = xr.DataArray(
        np.arange(169.0).reshape(13, 13), coords={"lat": lat, "lon": lon}
    )
    sub, region = uix._region_subset(da, "Asia")
    assert region == "Asia"
    assert sub.sizes["lat"] < 13 and sub.sizes["lon"] == 13
    assert float(sub.lat.min()) >= -12.0
    out, r = uix._region_subset(da, "Auto (full extent)")
    assert out is da and r is None
    out, r = uix._region_subset(da, "NotARegion")
    assert out is da and r is None
    sub2, r2 = uix._region_subset(da, "Ireland")
    assert r2 is None and sub2.sizes == da.sizes
    lon360 = np.arange(0.0, 360.0, 2.5)
    latg = np.linspace(-80.0, 80.0, 33)
    g = xr.DataArray(
        np.zeros((33, lon360.size)), coords={"lat": latg, "lon": lon360}
    )
    sub3, r3 = uix._region_subset(g, "Europe")
    assert r3 == "Europe"
    lons3 = np.asarray(sub3.lon.values)
    assert (lons3 >= 330.0).any() and (lons3 <= 60.0).any()
    assert ((lons3 <= 60.0) | (lons3 >= 330.0)).all()
    assert float(sub3.lat.min()) >= 30.0 and float(sub3.lat.max()) <= 75.0

    monkeypatch.setattr(uix, "_map_png", _fake_map_factory({}))
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    assert "region:" not in dash.stats_acc.titles[0]
    sel = dash._current_slice(dash._cache)
    arr, _ = dash._stats_array(sel, dash._cache_recipe)
    n_full = uix.compute_stats(np.asarray(arr.values))["n_valid"]
    ts_full = dash._ts_for_level()

    dash.region_w.value = "Asia"
    assert "region: Asia" in dash.stats_acc.titles[0]
    sub_arr, region = uix._region_subset(arr, "Asia")
    assert region == "Asia"
    n_asia = uix.compute_stats(np.asarray(sub_arr.values))["n_valid"]
    assert n_asia < n_full

    def _valid_pts(html):
        import re

        m = re.search(
            r'valid pts</span><span class="xrdb-stat-v">([^<]+)<', html
        )
        assert m, "valid-pts pair missing from the values card"
        return m.group(1)

    assert _valid_pts(dash.stats_html.value) == f"{n_asia:,}"
    ts_asia = dash._ts_for_level("Asia")
    assert ts_asia is not None and ts_full is not None
    assert not np.allclose(ts_asia["mean"], ts_full["mean"])
    ts_back = dash._ts_for_level()
    assert np.allclose(ts_back["mean"], ts_full["mean"])

    dash.region_w.value = "Ireland"
    assert "region:" not in dash.stats_acc.titles[0]
    assert _valid_pts(dash.stats_html.value) == f"{n_full:,}"


def test_region_bbox_prefers_earthkit_with_table_fallback(monkeypatch):
    """The region mask AND the no-overlap advisory use earthkit's OWN domain resolution when importable (the same bbox the map view uses); a failed/unavailable resolution falls back to the approximate table; resolutions are cached per name."""
    import types

    import xarray as xr

    calls = []

    class _Domain:
        def __init__(self, bbox):
            self.bbox = bbox

        @classmethod
        def from_string(cls, name, crs=None):
            calls.append(name)
            if name == "Asia":
                b = (30.0, 179.0, -20.0, 80.0)
            elif name == "Oceania":
                b = (3.0, 17.0, 50.0, 62.0)
            else:
                raise KeyError(name)
            return cls(
                types.SimpleNamespace(
                    to_latlon_bbox=types.SimpleNamespace(
                        to_cartopy_bounds=lambda b=b: b
                    )
                )
            )

    geo = types.ModuleType("earthkit.plots.geography")
    geo.domains = types.SimpleNamespace(Domain=_Domain)
    monkeypatch.setitem(sys.modules, "earthkit", types.ModuleType("earthkit"))
    monkeypatch.setitem(
        sys.modules, "earthkit.plots", types.ModuleType("earthkit.plots")
    )
    monkeypatch.setitem(sys.modules, "earthkit.plots.geography", geo)
    monkeypatch.setattr(uix, "_EK_BBOX", {})

    lat = np.linspace(-30.0, 30.0, 13)
    lon = np.linspace(100.0, 160.0, 13)
    da = xr.DataArray(np.zeros((13, 13)), coords={"lat": lat, "lon": lon})
    sub, region = uix._region_subset(da, "Asia")
    assert region == "Asia"
    assert sub.sizes["lat"] == 11 and float(sub.lat.min()) == -20.0
    uix._region_bbox("Asia")
    assert calls == ["Asia"]
    sub2, region2 = uix._region_subset(da, "Oceania")
    assert region2 is None and sub2 is da
    dash = MapStatsDashboard(demo_dataset())
    dash.region_w.value = "Oceania"
    domain, note = dash._domain_choice(da)
    assert domain is None and "no overlap" in note
    eu = xr.DataArray(
        np.zeros((17, 31)),
        coords={
            "lat": np.linspace(10.0, 90.0, 17),
            "lon": np.linspace(-60.0, 90.0, 31),
        },
    )
    sub3, region3 = uix._region_subset(eu, "Europe")
    assert region3 == "Europe"
    assert sub3.sizes["lat"] < 17 and sub3.sizes["lon"] < 31
    assert float(sub3.lat.min()) >= 30.0 and float(sub3.lat.max()) <= 75.0
    assert calls[-1] == "Europe"


def test_stats_charts_share_one_layout():
    """The three statistics charts share ONE fixed layout — identical figure size, identical axes rect, title on the same line — and nothing (rotated tick labels, titles) is clipped off the canvas, so stacked they line up pixel-perfectly with uniform heights."""
    import struct

    import matplotlib.pyplot as plt
    import xarray as xr

    fig, ax = uix._stats_axes("T")
    fig2, ax2 = uix._stats_axes("T2")
    assert tuple(round(v, 3) for v in ax.get_position().bounds) == (
        tuple(round(v, 3) for v in uix._STATS_AX)
    )
    assert ax2.get_position().bounds == ax.get_position().bounds
    assert ax.get_axisbelow() is True
    grid = ax.get_xgridlines()[0]
    assert grid.get_visible() and grid.get_linestyle() == "--"
    plt.close(fig)
    plt.close(fig2)

    fig, ax = uix._stats_axes("Time series (spatial mean ± p10–p90)")
    n = 8
    ax.set_xticks(range(n))
    long_labels = ["2005-12-01T18:00:00"] * n
    short = uix._short_time_labels(long_labels, list(range(n)))
    assert short == ["12-01 18:00"] * n
    ax.set_xticklabels(short, rotation=30, ha="right", fontsize=7)
    fig.canvas.draw()
    tick_ext = ax.get_xticklabels()[0].get_window_extent()
    assert tick_ext.y0 >= 0
    assert ax.title.get_window_extent().y1 <= fig.bbox.y1
    plt.close(fig)

    vals = np.linspace(0, 10, 200)

    da = xr.DataArray(
        np.linspace(0, 10, 40).reshape(4, 10),
        coords={
            "lat": np.linspace(-30, 30, 4),
            "lon": np.linspace(100, 160, 10),
        },
        dims=("lat", "lon"),
        name="t",
    )
    h = uix._hist_png(vals, "K", "air_temperature")
    z = uix._zonal_png(da, "K")
    ts = uix._timeseries_png(
        {"mean": [1.0, 2.0], "p10": [0.0, 1.0], "p90": [2.0, 3.0]},
        0,
        ["a", "b"],
        "K",
    )
    sizes = {struct.unpack(">II", b[16:24]) for b in (h, z, ts) if b}
    assert len(sizes) == 1
    assert sizes.pop() == (round(4.8 * 110), round(2.3 * 110))


def test_controls_play_row_above_buttons():
    dash = MapStatsDashboard(demo_dataset())
    kids = list(dash.controls().children)
    assert kids[4] is dash.time_w
    assert kids[-5] is dash.para_w
    assert kids[-4] is dash.play_row
    assert kids[-3] is dash.btn_box
    assert kids[-2] is dash.status_html
    assert kids[-1] is dash.prog_bar


def test_time_widgets_hidden_and_play_disabled_before_first_render():
    dash = MapStatsDashboard(demo_dataset())
    assert dash.time_w.layout.display == "none"
    assert dash.play_row.layout.display == "none"
    assert dash.play_w.disabled is True
    assert dash.ts_img.layout.display == "none"


def _png_size(png):
    import struct

    return struct.unpack(">II", png[16:24])


def test_map_png_frames_have_identical_pixel_size():
    """Every map render must come out at the SAME pixel size (fixed canvas — no tight crop)."""
    ds = demo_dataset()
    f0 = ds["u"].isel(time=0, plev=0).drop_vars(["lat", "lon"])
    f1 = ds["u"].isel(time=1, plev=1).drop_vars(["lat", "lon"])
    p0, _ = uix._map_png(
        f0,
        kind="contourf",
        title="short",
        cmap="turbo",
        domain=None,
        vmin=0.0,
        vmax=1.0,
    )
    p1, _ = uix._map_png(
        f1,
        kind="contourf",
        title="wind_speed · 2005-12-01 18:00 · level: 850 hPa",
        cmap="turbo",
        domain=None,
        vmin=0.0,
        vmax=1.0,
    )
    assert p0[:8] == b"\x89PNG\r\n\x1a\n"
    assert _png_size(p0) == _png_size(p1)


def test_stop_button_cancels_mid_frames(monkeypatch):
    """Stop during the frame loop: the build abandons at the next checkpoint, no session/GIF is produced, and Animate accepts the next click immediately."""
    calls = []
    saved = {}

    def _fake_map(data, kind, title, cmap, domain, vmin=None, vmax=None):
        calls.append(1)
        if len(calls) == 1:
            dash._on_stop(dash.stop_btn)
        return FAKE_PNG, ""

    monkeypatch.setattr(uix, "_map_png", _fake_map)
    monkeypatch.setattr(
        uix,
        "_save_gif",
        lambda p, path, duration=250: saved.update(pngs=list(p)) or path,
    )
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    calls.clear()
    dash._on_animate(None)
    assert len(calls) == 1
    assert "animation cancelled after 1 of 2 frames" in dash.status_html.value
    assert dash._session is None
    assert "pngs" not in saved
    assert dash.anim_btn.disabled is False
    assert dash.btn.disabled is False
    assert dash.play_w.disabled is True
    assert dash.stop_btn.disabled is True
    assert dash._busy is False


def test_stop_during_compute_memoizes_and_reuses(monkeypatch):
    """Stop during the ONE-OFF COMPUTE: the UI frees immediately, the compute thread runs to completion in the background, and the next attempt AWAITS the memoised result instead of computing twice."""
    import asyncio
    import time as time_mod

    events = []
    orig = MapStatsDashboard._compute_field

    def slow_field(self, pid):
        events.append("start")
        time_mod.sleep(0.3)
        events.append("done")
        return orig(self, pid)

    monkeypatch.setattr(MapStatsDashboard, "_compute_field", slow_field)
    monkeypatch.setattr(uix, "_map_png", lambda *a, **kw: (FAKE_PNG, ""))
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    dash = MapStatsDashboard(demo_dataset())
    dash.auto_w.value = False
    dash.product_w.value = "wind_speed"
    assert events == []

    async def scenario():
        async def clicker():
            await asyncio.sleep(0.12)
            dash._on_stop(dash.stop_btn)

        t = asyncio.create_task(clicker())
        await dash._task_animate()
        await t
        assert dash._busy is False
        assert "cancel" in dash.status_html.value
        assert dash._session is None
        await dash._task_animate()

    asyncio.run(scenario())
    assert events.count("start") == 1
    assert dash._session is not None
    assert "pre-rendered 2 steps" in dash.status_html.value


def test_set_progress_shows_and_hides():
    """The one-off-compute progress bar: hidden at build, driven with a clamp and a phase description, hidden again by a (0, 0) reset."""
    dash = MapStatsDashboard(demo_dataset())
    assert dash.prog_bar.layout.display == "none"
    dash._set_progress(2, 4)
    assert dash.prog_bar.layout.display != "none"
    assert dash.prog_bar.max == 4
    assert dash.prog_bar.value == 2
    assert dash.prog_bar.description == "compute"
    dash._set_progress(9, 4)
    assert dash.prog_bar.value == 4
    dash._set_progress(3, 6, "frames")
    assert dash.prog_bar.description == "frames"
    assert dash.prog_bar.max == 6
    dash._set_progress(0, 0)
    assert dash.prog_bar.layout.display == "none"


def test_load_progressive_batches_match_load():
    """Block-by-block materialisation equals a monolithic .load() (same graph, same chunks), ticks per block; non-dask fields fall back to a plain .load() with NO progress."""
    import dask.array as darray
    import xarray as xr

    arr = np.arange(24.0).reshape(4, 6)
    lazy = xr.DataArray(
        darray.from_array(arr, chunks=(2, 3)),
        coords={"lat": np.arange(4), "lon": np.arange(6)},
        dims=("lat", "lon"),
        name="t",
    )
    prog = {"done": 0, "total": 0}
    out = uix._load_progressive(lazy, prog)
    assert prog["total"] == 4
    assert prog["done"] == 4
    np.testing.assert_array_equal(out.values, arr)
    assert out.name == "t"
    np.testing.assert_array_equal(out["lat"].values, np.arange(4))

    eager = xr.DataArray(arr, name="t2")
    prog2 = {"done": 0, "total": 0}
    out2 = uix._load_progressive(eager, prog2)
    assert prog2 == {"done": 0, "total": 0}
    np.testing.assert_array_equal(out2.values, arr)


def test_load_progressive_distributed_futures(monkeypatch):
    """With an external cluster the blocks go as futures in ONE round trip; done-callbacks tick progress and gather keeps result order."""
    import types

    import dask.array as darray
    import xarray as xr

    class _Fut:
        def __init__(self, res):
            self.res = res

        def add_done_callback(self, cb):
            cb(self)

    class _Client:
        def compute(self, blocks):
            return [
                _Fut(np.asarray(b.compute(scheduler="synchronous")))
                for b in blocks
            ]

        def gather(self, futs):
            return [f.res for f in futs]

    dist = types.ModuleType("distributed")
    dist.get_client = lambda: _Client()
    monkeypatch.setitem(sys.modules, "distributed", dist)

    arr = np.arange(24.0).reshape(4, 6)
    lazy = xr.DataArray(darray.from_array(arr, chunks=(2, 3)), name="t")
    prog = {"done": 0, "total": 0}
    out = uix._load_progressive(lazy, prog)
    assert prog["total"] == 4
    assert prog["done"] == 4
    np.testing.assert_array_equal(out.values, arr)


def test_ensure_cache_shows_compute_progress(monkeypatch):
    """The one-off compute phase drives the progress bar and a per-chunk status line; the bar hides once the cache installs."""
    import asyncio
    import time as time_mod

    dash = MapStatsDashboard(demo_dataset())
    dash.auto_w.value = False
    dash.product_w.value = "wind_speed"
    field = MapStatsDashboard._compute_field(dash, "wind_speed")

    seen = []
    orig_set = dash._set_progress

    def rec(done, total):
        seen.append((done, total))
        orig_set(done, total)

    dash._set_progress = rec

    def stepping_field(self, pid):
        prog = {"done": 0, "total": 4}
        self._progress[pid] = prog
        time_mod.sleep(0.15)
        prog["done"] = 2
        time_mod.sleep(0.15)
        prog["done"] = 4
        time_mod.sleep(0.15)
        return field

    monkeypatch.setattr(MapStatsDashboard, "_compute_field", stepping_field)

    async def scenario():
        await dash._ensure_cache_async("wind_speed")

    asyncio.run(scenario())
    assert any(d == 2 and t == 4 for d, t in seen)
    assert any(d == 4 and t == 4 for d, t in seen)
    assert seen[-1] == (0, 0)
    assert dash.prog_bar.layout.display == "none"
    assert "chunks (100%)" in dash.status_html.value
    assert dash._cache_pid == "wind_speed"


def test_control_change_during_animate_stops_and_rerenders(monkeypatch):
    """A control change while a pre-render runs acts as an implicit Stop: the build cancels itself and the NEW selection renders right after."""
    import asyncio

    captured = {}

    def _fake_map(data, kind, title, cmap, domain, vmin=None, vmax=None):
        captured.update(kind=kind, cmap=cmap)
        return FAKE_PNG, ""

    monkeypatch.setattr(uix, "_map_png", _fake_map)
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"

    async def scenario():
        async def clicker():
            dash.cmap_w.value = "plasma"

        t = asyncio.create_task(clicker())
        await dash._task_animate()
        await t

    asyncio.run(scenario())
    assert dash._session is None
    assert "rendered wind_speed" in dash.status_html.value
    assert captured["cmap"] == "plasma"
    assert dash._busy is False
    assert dash.anim_btn.disabled is False


def test_stale_session_discarded_when_settings_change_silently(monkeypatch):
    """With auto-refresh OFF a mid-build control change cannot rerender, so the completed build must NOT commit a session that no longer matches the view (view-signature guard)."""
    import asyncio

    saved = {}
    monkeypatch.setattr(uix, "_map_png", lambda *a, **kw: (FAKE_PNG, ""))
    monkeypatch.setattr(
        uix,
        "_save_gif",
        lambda p, path, duration=250: saved.update(pngs=list(p)) or path,
    )
    dash = MapStatsDashboard(demo_dataset())
    dash.auto_w.value = False
    dash.product_w.value = "wind_speed"

    async def scenario():
        async def clicker():
            while dash._busy_phase != "frames":
                await asyncio.sleep(0)
            dash.cmap_w.value = "plasma"

        t = asyncio.create_task(clicker())
        await dash._task_animate()
        await t

    asyncio.run(scenario())
    assert dash._session is None
    assert dash.play_w.disabled is True
    assert "settings changed during the pre-render" in dash.status_html.value
    assert "pngs" not in saved


def test_time_change_during_animate_does_not_cancel(monkeypatch):
    """A Time click during the build must NOT cancel it — the running task sweeps every step anyway and its success path serves the new time."""
    import asyncio

    calls = []

    def _fake_map(data, kind, title, cmap, domain, vmin=None, vmax=None):
        calls.append(title)
        return FAKE_PNG, ""

    monkeypatch.setattr(uix, "_map_png", _fake_map)
    monkeypatch.setattr(uix, "_save_gif", lambda p, path, duration=250: path)
    dash = MapStatsDashboard(demo_dataset())
    dash.product_w.value = "wind_speed"
    calls.clear()

    async def scenario():
        async def clicker():
            dash.time_w.value = 1

        t = asyncio.create_task(clicker())
        await dash._task_animate()
        await t

    asyncio.run(scenario())
    assert dash._session is not None
    assert len(calls) == 2
    assert "settings changed" not in dash.status_html.value
    assert dash.play_w.disabled is False
    assert bytes(dash.map_img.value) == dash._session["map"][1]


def test_parallel_frames_stop_cancels_pending_futures(monkeypatch):
    """The dask-parallel frame tier honours should_stop(): pending worker futures are cancelled and None is returned so the caller abandons the build (fake distributed module — the real one is GADI-only)."""
    import asyncio
    import types

    class _Fut:
        def __init__(self, i):
            self.key = f"k{i}"
            self._done = i == 0
            self.cancelled = False

        def done(self):
            return self._done

        def cancel(self):
            self.cancelled = True

        def result(self):
            return (FAKE_PNG + self.key.encode(), "")

    futs = [_Fut(0), _Fut(1)]

    def _as_completed(fs):
        yield fs[0]
        yield fs[1]

    fake_dist = types.ModuleType("distributed")
    fake_dist.as_completed = _as_completed
    monkeypatch.setitem(sys.modules, "distributed", fake_dist)

    class _Client:
        def map(self, fn, steps, titles, **kw):
            return futs

    state = {"stop": False}

    def _progress(d, t):
        if d >= 1:
            state["stop"] = True

    field = demo_dataset()["u"].isel(plev=0)
    res = asyncio.run(
        uix._parallel_frames(
            _Client(),
            field,
            ["t0", "t1"],
            kind="contourf",
            cmap="turbo",
            domain=None,
            vmin=0.0,
            vmax=1.0,
            scale=None,
            progress=_progress,
            should_stop=lambda: state["stop"],
        )
    )
    assert res is None
    assert futs[0].cancelled is False
    assert futs[1].cancelled is True


def test_compute_route_note_without_client():
    note = uix._compute_route_note()
    assert "in-kernel" in note
    assert "processes=True" in note


def test_compute_route_note_detects_client_mode(monkeypatch):
    import types
    from types import SimpleNamespace as NS

    fake = types.ModuleType("distributed")
    fake.get_client = lambda: NS(cluster=NS(processes=False))
    monkeypatch.setitem(sys.modules, "distributed", fake)
    assert "threads-only" in uix._compute_route_note()

    fake.get_client = lambda: NS(cluster=NS(processes=True))
    assert "external dask cluster" in uix._compute_route_note()
