import matplotlib

matplotlib.use("Agg")
import pytest

import xr_diag.plotting.renderer_earthkit as re
from xr_diag.datasets import demo_dataset
from xr_diag.ui import DerivedVarUI, LoaderUI


def _fake_animate(data, **kw):
    return {"gif": "out/x.gif", "paths": ["out/x_0000.png"]}


def test_ui_builds_animate_panel():
    ui = DerivedVarUI(demo_dataset())
    for attr in (
        "product_w",
        "kind_w",
        "region_w",
        "cmap_w",
        "dur_w",
        "interactive_w",
        "btn",
    ):
        assert getattr(ui, attr) is not None
    assert ui.btn.description == "Animate"
    assert "Europe" in list(ui.region_w.options)
    assert not hasattr(ui, "backend_w")
    assert not hasattr(ui, "color_w")


def test_ui_region_always_enabled():
    ui = DerivedVarUI(demo_dataset())
    assert ui.region_w.disabled is False


def test_ui_forwards_region_and_cmap_to_animate(monkeypatch):
    ui = DerivedVarUI(demo_dataset())
    ui.product_w.value = "wind_speed"
    ui._update_kinds(None)
    ui.kind_w.value = "contourf"
    ui.region_w.value = "Europe"
    ui.cmap_w.value = "plasma"
    captured = {}

    def _rec(data, **kw):
        captured.update(kw)
        return _fake_animate(data, **kw)

    monkeypatch.setattr(re, "animate", _rec)
    ui._on_animate(None)
    assert captured.get("domain") == "Europe"
    assert captured.get("cmap") == "plasma"
    assert captured.get("kind") == "contourf"


def test_ui_auto_region_is_none_domain(monkeypatch):
    ui = DerivedVarUI(demo_dataset())
    ui.product_w.value = "wind_speed"
    ui._update_kinds(None)
    ui.kind_w.value = "contourf"
    captured = {}

    def _rec(data, **kw):
        captured.update(kw)
        return _fake_animate(data, **kw)

    monkeypatch.setattr(re, "animate", _rec)
    ui.region_w.value = "Auto (full extent)"
    ui._on_animate(None)
    assert captured.get("domain") is None


def test_ui_display_builds_panel():
    ui = DerivedVarUI(demo_dataset())
    box = ui.display()
    assert hasattr(box, "children")


def test_ui_promotes_vector_to_quiver(monkeypatch):
    ui = DerivedVarUI(demo_dataset())
    ui.product_w.value = "wind_vector"
    ui._update_kinds(None)
    ui.kind_w.options = ["contourf", "quiver", "barbs", "streamplot"]
    ui.kind_w.value = "contourf"
    captured = {}

    def _rec(data, **kw):
        captured.update(kw)
        return _fake_animate(data, **kw)

    monkeypatch.setattr(re, "animate", _rec)
    ui._on_animate(None)
    assert captured.get("kind") == "quiver"

    ui = LoaderUI()
    ui.source_w.value = "Demo (synthetic)"
    ui._on_load(None)
    assert ui.ds is not None
    assert "t" in ui.ds.data_vars
    assert len(ui.ds.data_vars) >= 5
    assert ui.host is not None
    assert ui.animate_section is not None


def test_loader_display_returns_hbox():
    ui = LoaderUI()
    box = ui.display()
    assert hasattr(box, "children")


def test_ui_has_composable_parts():
    ui = DerivedVarUI(demo_dataset())
    ctrl = ui.controls()
    out = ui.output()
    info = ui.info()
    assert ctrl is not None and hasattr(ctrl, "children")
    assert out is ui.out
    assert (
        getattr(info, "_trait_values", {}).get(
            "_selected_index", info.selected_index
        )
        is None
    )
    names = {getattr(c, "description", None) for c in ctrl.children}
    assert "Animate" in names
    assert "Detected roles:" not in names


def test_loader_sidebar_structure():
    ui = LoaderUI()
    ui.source_w.value = "Demo (synthetic)"
    ui._on_load(None)
    hbox = ui.display()
    assert hasattr(hbox, "children") and len(hbox.children) == 2
    sidebar, main = hbox.children
    assert isinstance(main, __import__("ipywidgets").widgets.Output)
    from ipywidgets import VBox, Accordion

    assert isinstance(sidebar, VBox)
    assert ui.host is not None
    assert ui.host.out is main


def test_datasetinfo_lists_contents_and_filters():
    from xr_diag.ui import DatasetInfoUI

    ui = DatasetInfoUI(demo_dataset())
    html = ui.contents_html.value
    assert "u" in html and "t" in html and "p" in html
    assert (
        "air_temperature" not in html or "u" in html
    )
    opts = list(ui.products_select.options)
    assert "wind_speed" in opts
    assert len(opts) == len(ui._products)
    ui.filter_w.value = "wind"
    assert all("wind" in p for p in ui.products_select.options)
    assert len(ui.products_select.options) < len(opts)
    ui.filter_w.value = ""
    assert len(ui.products_select.options) == len(opts)
    hbox = ui.display()
    assert len(hbox.children) == 2


def test_loader_set_dataset_accepts_ds():
    import ipywidgets as W
    from xr_diag.ui import LoaderUI

    ui = LoaderUI()
    ui.set_dataset(demo_dataset())
    assert ui.ds is not None
    assert ui.host is not None
    assert ui.host.out is ui.main_out
    assert len(ui.animate_section.children) == 2
    box = ui.display()
    assert isinstance(box.children[0], W.VBox)
    assert isinstance(box.children[1], W.Output)


def test_ui_info_scroll_capped():
    ui = DerivedVarUI(demo_dataset())
    info = ui.info()
    assert info.selected_index is None
    scroll = info.children[0]
    assert scroll.layout.max_height == "300px"
    assert scroll.layout.overflow == "hidden auto"
    assert len(scroll.children[0].children) == 3
