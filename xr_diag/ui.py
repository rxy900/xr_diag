"""ipywidgets UI for inspecting and animating derived products."""

from IPython.display import Image, clear_output, display
import ipywidgets as widgets

from xr_diag.api.inspector import DatasetInspector
from xr_diag.plotting import renderer_earthkit

_NAMED_DOMAINS = [
    "Global",
    "Europe",
    "Central Europe",
    "Northeast Europe",
    "Northwest Europe",
    "Southeast Europe",
    "Southwest Europe",
    "Mediterranean",
    "Denmark",
    "Ireland",
    "Svalbard",
    "Africa",
    "Antarctic",
    "Arctic",
    "Asia",
    "Oceania",
    "North Atlantic",
    "North America",
    "South America",
    "Contiguous United States",
]

_VECTOR_KINDS = {"quiver", "barbs", "streamplot"}


def _header(text, sub=False):
    """A bold section label for a sidebar panel."""
    size = "13px" if sub else "14px"
    return widgets.HTML(
        f'<div style="font-weight:700;font-size:{size};margin:4px 0 2px 0;">'
        f"{text}</div>"
    )


class DerivedVarUI:
    """Single Animate panel for derived products."""

    def __init__(self, ds):
        self.insp = DatasetInspector(ds)
        self._build_panel()

    def _build_panel(self):
        report = self.insp.report()

        def _roles_html(r):
            body = "".join(
                f'<font color="green">&#10003;</font> {role} '
                f"<small>({arr.name})</small><br>"
                for role, arr in r.items()
            )
            return f"<b>Detected roles:</b><br>{body or 'none detected'}"

        def _needs_html(rep):
            items = [
                (pid, info["missing"])
                for pid, info in sorted(rep.items())
                if info["status"] == "needs_input"
            ]
            if not items:
                return "<b>Not available:</b> none - everything is computable!"
            body = "".join(
                f"&#10007; <b>{pid}</b> <small>({m})</small><br>"
                for pid, m in items
            )
            return f"<b>Not available:</b><br>{body}"

        self.roles_box = widgets.HTML(_roles_html(self.insp.detected_roles()))
        self.needs_box = widgets.HTML(_needs_html(report))
        self.amb_box = widgets.HTML(self._amb_html())

        available = sorted(self.insp.available_products())
        self.product_w = widgets.Dropdown(
            options=available or ["(no products)"],
            description="Product:",
            layout=widgets.Layout(width="100%"),
        )
        self.kind_w = widgets.Dropdown(
            options=[],
            description="Plot:",
            layout=widgets.Layout(width="100%"),
        )
        self.region_w = widgets.Dropdown(
            options=["Auto (full extent)"] + _NAMED_DOMAINS,
            value="Auto (full extent)",
            description="Region:",
            layout=widgets.Layout(width="100%"),
        )
        self.cmap_w = widgets.Dropdown(
            options=[
                "turbo",
                "viridis",
                "plasma",
                "cividis",
                "inferno",
                "magma",
                "coolwarm",
                "RdBu_r",
                "twilight_shifted",
                "BrBG_r",
            ],
            value="turbo",
            description="Colormap:",
        )
        self.dur_w = widgets.IntSlider(
            value=250, min=50, max=1000, step=50, description="Frame (ms):"
        )
        self.interactive_w = widgets.Checkbox(
            value=False, description="Interactive (Browser slider)"
        )
        self.btn = widgets.Button(
            description="Animate", button_style="success"
        )
        self.out = widgets.Output()

    def _amb_html(self):
        """Structured multi-match refusal records (roles the ladder refused)."""
        amb = getattr(self.insp, "ambiguities", [])
        if not amb:
            return ""
        rows = "".join(
            f"&#9888; <b>{a['role']}</b> <small>({a['reason']}; candidates: "
            + ", ".join(c["variable"] for c in a["candidates"])
            + ")</small><br>"
            for a in amb
        )
        return (
            "<b>Ambiguous (refused; bind explicitly to resolve):</b><br>"
            + rows
        )

    def _update_kinds(self, change=None):
        pid = self.product_w.value
        if pid and pid in self.insp.recipes:
            kinds = list(self.insp.plot_options(pid))
            self.kind_w.options = kinds
            self.kind_w.value = (
                self.kind_w.options[0] if self.kind_w.options else None
            )

    def _on_animate(self, _):
        with self.out:
            clear_output(wait=True)
            pid, kind = self.product_w.value, self.kind_w.value
            if not pid or pid not in self.insp.recipes:
                print("Nothing selected.")
                return
            try:
                data = self.insp.compute(pid)
                issues = self.insp.validate_output(pid, data)
                if issues:
                    display(
                        widgets.HTML(
                            '<span style="background:#fff3cd;color:#856404;'
                            "border:1px solid #ffeeba;border-radius:4px;"
                            'padding:2px 8px;">&#9888; outside declared range: '
                            + "; ".join(str(i) for i in issues)[:300]
                            + "</span>"
                        )
                    )
                is_vec = "uv" in data.dims
                if is_vec and kind not in _VECTOR_KINDS:
                    kind = "quiver"
                domain = self.region_w.value
                if domain == "Auto (full extent)":
                    domain = None
                res = renderer_earthkit.animate(
                    data,
                    kind=kind,
                    interactive=self.interactive_w.value,
                    duration=self.dur_w.value,
                    cmap=self.cmap_w.value,
                    domain=domain,
                    outdir=f"out/anim/{pid}",
                    basename="frame",
                )
                if self.interactive_w.value:
                    display(res["browser"].show())
                    print(f"Interactive: {pid} ({kind}) over time")
                else:
                    display(Image(res["gif"]))
                    print(
                        f"Animated: {pid} ({kind}) -> {res['gif']} "
                        f"({len(res['paths'])} frames)"
                    )
            except Exception as exc:
                print(f"Failed: {exc}")

    def _wire(self):
        self.product_w.observe(self._update_kinds, names="value")
        self.btn.on_click(self._on_animate)
        self._update_kinds(None)

    def controls(self):
        """The Animate control widgets, ready to embed in a sidebar."""
        return widgets.VBox(
            [
                self.product_w,
                self.kind_w,
                self.region_w,
                self.cmap_w,
                self.dur_w,
                self.interactive_w,
                self.btn,
            ],
            layout=widgets.Layout(width="100%"),
        )

    def output(self):
        """The animation output pane."""
        return self.out

    def info(self):
        """Detected-roles / ambiguous / not-available info in a collapsed Accordion."""
        body = widgets.VBox([self.roles_box, self.amb_box, self.needs_box])
        scroll = widgets.Box(
            [body],
            layout=widgets.Layout(
                max_height="300px", overflow="hidden auto", padding="0 6px 0 0"
            ),
        )
        acc = widgets.Accordion(children=[scroll], titles=("Dataset info",))
        acc.selected_index = None
        return acc

    def display(self):
        """Wire (once) and show a self-contained Animate panel."""
        self._wire()
        left = widgets.VBox(
            [self.controls(), self.info()],
            layout=widgets.Layout(width="380px"),
        )
        hbox = widgets.HBox(
            [left, self.out], layout=widgets.Layout(width="100%")
        )
        display(hbox)
        return hbox


class LoaderUI:
    """Dataset loader panel feeding a ``DerivedVarUI``."""

    _SOURCES = [
        "Demo (synthetic)",
        "WB00 example (small real)",
        "WB00 (full year)",
        "ERA5 (RT52 reanalysis)",
    ]

    def __init__(self, ui_class=DerivedVarUI):
        self.ui_class = ui_class
        self.ds = None
        self.host = None
        self.source_w = widgets.Dropdown(
            options=self._SOURCES,
            value="WB00 example (small real)",
            description="Source:",
        )
        self.var_w = widgets.SelectMultiple(
            options=["u", "v", "t", "q"],
            value=["u", "v", "t", "q"],
            description="Variables:",
            layout=widgets.Layout(width="180px"),
        )
        self.res_w = widgets.Dropdown(
            options=["5.625deg", "2.8125deg", "1.40625deg"],
            value="5.625deg",
            description="Resolution:",
        )
        self.ntime_w = widgets.IntSlider(
            value=16, min=2, max=96, step=2, description="Time steps:"
        )
        self.grid_w = widgets.IntSlider(
            value=8, min=1, max=32, step=1, description="Grid step:"
        )
        self.year_w = widgets.IntText(value=1959, description="Year(ish):")
        self.load_btn = widgets.Button(description="Load", button_style="info")
        self.load_btn.on_click(self._on_load)
        self.main_out = widgets.Output()
        self.animate_section = widgets.VBox([])

    def _load_ds(self):
        from xr_diag.datasets import (
            demo_dataset,
            era5_example,
            load_wb00_full,
            wb00_example,
        )

        src = self.source_w.value
        if src == "Demo (synthetic)":
            return demo_dataset()
        if src == "WB00 example (small real)":
            return wb00_example(
                list(self.var_w.value),
                self.res_w.value,
                ntime=self.ntime_w.value,
            )
        if src == "WB00 (full year)":
            return load_wb00_full(
                self.var_w.value, self.res_w.value, self.year_w.value
            )
        return era5_example(
            list(self.var_w.value),
            ntime=self.ntime_w.value,
            grid_step=self.grid_w.value,
        )

    def _on_load(self, _):
        with self.main_out:
            clear_output(wait=True)
            try:
                self.ds = self._load_ds()
            except Exception as exc:
                print(f"Load failed: {exc}")
                return
            print(
                f"Loaded: vars={list(self.ds.data_vars)} dims={dict(self.ds.sizes)}"
            )
            display(self.ds)
        self.host = self.ui_class(self.ds)
        self.host.out = self.main_out
        self.host._wire()
        self.animate_section.children = [
            self.host.controls(),
            self.host.info(),
        ]

    def auto_load(self):
        """Triggers the default source so the UI is populated on first run."""
        self._on_load(None)

    def set_dataset(self, ds):
        """Accept a pre-loaded xarray Dataset directly (no catalog load)."""
        self.ds = ds
        with self.main_out:
            clear_output(wait=True)
            print(f"Dataset: vars={list(ds.data_vars)} dims={dict(ds.sizes)}")
            display(ds)
        self.host = self.ui_class(ds)
        self.host.out = self.main_out
        self.host._wire()
        self.animate_section.children = [
            self.host.controls(),
            self.host.info(),
        ]

    def display(self):
        loader_controls = widgets.VBox(
            [
                self.source_w,
                self.var_w,
                self.res_w,
                self.ntime_w,
                self.grid_w,
                self.year_w,
                self.load_btn,
            ],
            layout=widgets.Layout(width="100%"),
        )
        sidebar = widgets.VBox(
            [
                _header("Load data"),
                loader_controls,
                _header("Animate"),
                self.animate_section,
            ],
            layout=widgets.Layout(width="380px"),
        )
        return widgets.HBox(
            [sidebar, self.main_out], layout=widgets.Layout(width="100%")
        )


class DatasetInfoUI:
    """Read-only dashboard for an already-loaded xarray Dataset."""

    def __init__(self, ds):
        self.ds = ds
        self.insp = DatasetInspector(ds)
        self._products = sorted(self.insp.available_products())
        self._build_widgets()
        self._wire()

    def _build_widgets(self):
        self.contents_html = widgets.HTML(
            self._contents_html(), layout=widgets.Layout(width="100%")
        )
        available = self._products or ["(no products)"]
        self.products_select = widgets.Select(
            options=available,
            rows=min(20, len(available)),
            layout=widgets.Layout(width="100%"),
        )
        self.filter_w = widgets.Text(
            value="",
            description="Filter:",
            layout=widgets.Layout(width="100%"),
        )
        self.count_html = widgets.HTML(
            f"<b>{len(self._products)}</b> derived variables available"
        )

    def _contents_html(self):
        rows = []
        for name, var in self.ds.data_vars.items():
            dims = ", ".join(str(d) for d in var.dims)
            shape = " \u00d7 ".join(str(s) for s in var.shape)
            units = var.attrs.get("units", "")
            rows.append(
                f"<tr><td>{name}</td><td>{dims}</td><td>{shape}</td>"
                f"<td>{units}</td></tr>"
            )
        head = (
            "<tr><th style='text-align:left'>var</th>"
            "<th style='text-align:left'>dims</th>"
            "<th style='text-align:left'>shape</th>"
            "<th style='text-align:left'>units</th></tr>"
        )
        body = (
            "\n".join(rows)
            or "<tr><td colspan=4>(no data variables)</td></tr>"
        )
        coords = ", ".join(str(c) for c in self.ds.coords) or "none"
        dims = ", ".join(str(d) for d in self.ds.dims) or "none"
        md = "box-shadow:0 0 6px rgba(0,0,0,.15);"
        return (
            f"<div style='{md}padding:8px;max-height:420px;overflow:auto'>"
            f"<b>Data variables</b><table>{head}{body}</table>"
            f"<br><b>Coordinates:</b> {coords}"
            f"<br><b>Dimensions:</b> {dims}</div>"
        )

    def _on_filter(self, change=None):
        term = (self.filter_w.value or "").strip().lower()
        matched = (
            [p for p in self._products if term in p.lower()]
            if term
            else self._products
        )
        self.products_select.options = matched or ["(no match)"]
        self.products_select.rows = min(20, len(matched) or 1)
        n = len(self._products)
        m = len(matched)
        if term:
            self.count_html.value = (
                f"<b>{n}</b> derived variables available"
                f" &middot; <b>{m}</b> match "
                f"'{self.filter_w.value}'"
            )
        else:
            self.count_html.value = f"<b>{n}</b> derived variables available"

    def _wire(self):
        self.filter_w.observe(self._on_filter, names="value")

    def display(self):
        left = widgets.VBox(
            [_header("Dataset contents"), self.contents_html],
            layout=widgets.Layout(width="55%"),
        )
        right = widgets.VBox(
            [
                _header("Available derived variables"),
                self.count_html,
                self.filter_w,
                self.products_select,
            ],
            layout=widgets.Layout(width="45%"),
        )
        hbox = widgets.HBox([left, right], layout=widgets.Layout(width="100%"))
        display(hbox)
        return hbox
