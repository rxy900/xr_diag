"""Map + statistics dashboard for derived products (ipywidgets)."""

import asyncio
import html as _html
import inspect
import os
import time as _time

import ipywidgets as widgets
import numpy as np

from xr_diag.api.inspector import DatasetInspector
from xr_diag.ui import _NAMED_DOMAINS, _VECTOR_KINDS

__all__ = ["MapStatsDashboard", "compute_stats"]

_CMAPS = [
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
]

_VERTICAL_DIMS = ("plev", "lev", "level", "vertical", "pressure_level")

_DIVERGING_CMAPS = {"coolwarm", "RdBu_r", "BrBG_r"}

_CSS = """
<style>
.xrdb-header { background: linear-gradient(90deg,#0f3460 0%,#16537e 60%,#0ea5a4 130%);
  color:#fff; border-radius:12px; padding:12px 16px; margin:4px 0 8px 0;
  box-shadow:0 2px 8px rgba(15,52,96,.25); }
.xrdb-header .t { font:700 17px/1.3 system-ui,-apple-system,"Segoe UI",sans-serif; }
.xrdb-header .s { font:400 12px/1.6 system-ui; color:#dbeafe; }
.xrdb-header .p { font:600 12px/1.6 ui-monospace,Menlo,Consolas,monospace; color:#ccfbf1; }
.xrdb-card { background:#fff; border:1px solid #e2e8f0; border-radius:10px;
  padding:8px 10px; margin:4px 0; box-shadow:0 1px 3px rgba(15,23,42,.08); }
.xrdb-cardtitle { font:700 11px/1.4 system-ui; color:#334155; text-transform:uppercase;
  letter-spacing:.06em; margin:4px 0 4px 0; }
.xrdb-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr));
  gap:2px 18px; padding:4px 0 2px 0; }
.xrdb-stat { display:flex; justify-content:space-between; align-items:baseline;
  gap:8px; min-width:0; padding:1.5px 0; }
.xrdb-stat-k { font:600 9px/1.6 system-ui; color:#64748b; text-transform:uppercase;
  letter-spacing:.05em; white-space:nowrap; }
.xrdb-stat-v { font:700 12.5px/1.4 ui-monospace,Menlo,Consolas,monospace; color:#0f3460; }
.xrdb-stat-title { font:700 14px/1.4 system-ui; color:#0f172f; margin-bottom:2px; }
.xrdb-units { font:500 12px ui-monospace,Menlo,monospace; color:#0ea5a4; }
.xrdb-badge { display:inline-block; border-radius:999px; padding:2px 10px;
  font:600 11px/1.6 system-ui; margin:2px 6px 6px 0; }
.xrdb-badge-ok { background:#dcfce7; color:#166534; border:1px solid #86efac; }
.xrdb-badge-warn { background:#fef3c7; color:#92400e; border:1px solid #fcd34d; }
.xrdb-badge-none { background:#f1f5f9; color:#475569; border:1px solid #cbd5e1; }
.xrdb-error { background:#fef2f2; color:#991b1b; border:1px solid #fecaca;
  border-radius:8px; padding:6px 10px; font:400 12px/1.4 ui-monospace,monospace; margin:4px 0; }
.xrdb-note { background:#fffbeb; color:#92400e; border:1px solid #fde68a;
  border-radius:8px; padding:6px 10px; font:400 12px/1.4 system-ui; margin:4px 0; }
.xrdb-status { font:500 12px/1.4 system-ui; color:#475569; padding:4px 8px;
  background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; }
.xrdb-status-error { background:#fef2f2; color:#991b1b; border-color:#fecaca; }
.xrdb-status-warn { background:#fffbeb; color:#92400e; border-color:#fde68a; }
.xrdb-slice { font:500 11.5px/1.5 ui-monospace,Menlo,monospace; color:#475569;
  padding:4px 2px; }
</style>
"""

_HINT = (
    '<div class="xrdb-card"><div class="xrdb-stat-title">No product rendered yet</div>'
    "Pick a product on the left. The map and every statistic on this pane "
    "always describe the <b>same slice</b> of the same computed field. "
    "Turn auto-refresh off to render manually.</div>"
)


def _plt():
    import matplotlib.pyplot as plt

    return plt


def _fmt(x):
    """Compact number formatting for the statistics values (None / non-finite -> dash)."""
    if x is None:
        return "—"
    x = float(x)
    if not np.isfinite(x):
        return "—"
    return f"{x:.5g}"


def compute_stats(values):
    """Summary statistics for any numeric array (NaN/Inf aware)."""
    vals = np.asarray(values, dtype="float64").ravel()
    finite = vals[np.isfinite(vals)]
    st = {
        "n_total": int(vals.size),
        "n_valid": int(finite.size),
        "nan_pct": (100.0 * (vals.size - finite.size) / vals.size)
        if vals.size
        else 0.0,
    }
    keys = ("min", "max", "mean", "median", "std", "p10", "p90", "range")
    if finite.size == 0:
        st.update({k: None for k in keys})
        return st
    p10, p90 = np.percentile(finite, [10, 90])
    st.update(
        min=float(finite.min()),
        max=float(finite.max()),
        mean=float(finite.mean()),
        median=float(np.median(finite)),
        std=float(finite.std()),
        p10=float(p10),
        p90=float(p90),
        range=float(finite.max() - finite.min()),
    )
    return st


def _fig_png(fig):
    """Figure -> PNG bytes at the figure's FIXED canvas size (no tight crop — per-frame titles/ticks must not change the pixel size), always closing the figure."""
    import io

    plt = _plt()
    try:
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        return buf.getvalue()
    finally:
        plt.close(fig)


_STATS_FIGSIZE = (4.8, 2.3)
_STATS_AX = (0.17, 0.22, 0.81, 0.60)


def _short_time_labels(labels, ticks):
    """Compact ISO-ish time labels for the time-series x ticks: seconds dropped always, the year dropped when every tick shares it — full "2005-12-01T18:00:00" labels rotated 30 degrees clipped off the shared canvas."""
    shown = [str(labels[t]) if t < len(labels) else str(t) for t in ticks]
    if all(len(s) >= 16 and s[4] == "-" and s[10] == "T" for s in shown):
        if len({s[:4] for s in shown}) == 1:
            shown = [s[5:16] for s in shown]
        else:
            shown = [s[:16] for s in shown]
        shown = [s.replace("T", " ") for s in shown]
    return shown


def _stats_axes(title):
    """The three statistics charts share ONE layout: identical figure size, identical axes rect, title on the same line — stacked full-width they line up pixel-perfectly, with uniform heights and nothing encroaching on a neighbour."""
    fig = _plt().figure(figsize=_STATS_FIGSIZE, dpi=110)
    ax = fig.add_axes(_STATS_AX)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_axisbelow(True)
    ax.grid(alpha=0.4, linewidth=0.5, linestyle="--")
    return fig, ax


def _hist_png(vals, units, name):
    """Distribution of the current slice (histogram + mean/median lines)."""
    vals = np.asarray(vals, dtype="float64").ravel()
    finite = vals[np.isfinite(vals)]
    fig, ax = _stats_axes("Histogram")
    if finite.size:
        ax.hist(
            finite, bins=40, color="#0ea5a4", edgecolor="white", linewidth=0.3
        )
        mean, med = float(finite.mean()), float(np.median(finite))
        ax.axvline(mean, color="#0f3460", lw=1.4, label=f"mean {_fmt(mean)}")
        ax.axvline(
            med, color="#64748b", lw=1.2, ls="--", label=f"median {_fmt(med)}"
        )
        ax.legend(fontsize=8, frameon=False)
    else:
        ax.text(
            0.5,
            0.5,
            "no finite values",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=10,
            color="#64748b",
        )
    ax.set_xlabel(f"{name} [{units}]" if units else name, fontsize=9)
    ax.set_ylabel("count", fontsize=9)
    ax.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return _fig_png(fig)


def _zonal_png(arr, units=""):
    """Zonal-mean profile of the current slice; None when there is no lon."""
    lon = (
        "lon"
        if "lon" in arr.dims
        else ("longitude" if "longitude" in arr.dims else None)
    )
    if lon is None:
        return None
    zm = arr.mean(lon)
    latname = (
        "lat"
        if "lat" in arr.coords
        else ("latitude" if "latitude" in arr.coords else None)
    )
    x = (
        np.asarray(zm.coords[latname].values)
        if latname
        else np.arange(zm.size)
    )
    y = np.asarray(zm.values, dtype="float64")
    finite_y = y[np.isfinite(y)]
    base = min(float(finite_y.min()), 0.0) if finite_y.size else 0.0
    fig, ax = _stats_axes("Zonal mean" + (f" [{units}]" if units else ""))
    ax.plot(x, y, color="#0f3460", lw=1.8)
    ax.fill_between(x, y, base, color="#0ea5a4", alpha=0.12)
    ax.set_xlabel(
        f"{latname or 'index'} (degrees)" if latname else "index", fontsize=9
    )
    ax.set_ylabel("mean", fontsize=9)
    ax.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return _fig_png(fig)


def _timeseries_png(tstats, i, labels, units):
    """Time-series card: per-step spatial mean with a p10–p90 band and the CURRENT time step marked — the marker moves as the time selection (or the play head) advances, so the linked mode reads as a cursor on the product's temporal evolution."""
    mean = np.asarray(tstats["mean"], dtype="float64")
    p10 = np.asarray(tstats["p10"], dtype="float64")
    p90 = np.asarray(tstats["p90"], dtype="float64")
    n = mean.size
    x = np.arange(n)
    fig, ax = _stats_axes(
        "Time series (spatial mean ± p10–p90)"
        + (f" [{units}]" if units else "")
    )
    ax.fill_between(x, p10, p90, color="#0ea5a4", alpha=0.15, label="p10–p90")
    ax.plot(x, mean, color="#0f3460", lw=1.8, label="spatial mean")
    if 0 <= i < n and np.isfinite(mean[i]):
        ax.axvline(i, color="#b45309", lw=1.4, ls="--")
        ax.plot([i], [mean[i]], "o", color="#b45309", ms=5)
    step = max(1, n // 6)
    ticks = list(x[::step])
    if n - 1 not in ticks:
        ticks.append(n - 1)
    ax.set_xticks(ticks)
    if labels:
        ax.set_xticklabels(
            _short_time_labels(labels, ticks),
            rotation=30,
            ha="right",
            fontsize=7,
        )
    ax.set_ylabel("mean", fontsize=9)
    ax.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    return _fig_png(fig)


def _map_png(data, kind, title, cmap, domain, vmin=None, vmax=None):
    """Render one slice to map PNG bytes (the dashboard's single render seam)."""
    import matplotlib.pyplot as plt

    before = set(plt.get_fignums())
    try:
        errors = []
        try:
            from xr_diag.plotting import renderer_earthkit as rek

            obj = rek.plot(
                data,
                kind=kind,
                title=title,
                cmap=cmap,
                domain=domain,
                vmin=vmin,
                vmax=vmax,
            )
            return rek.png_bytes(obj), ""
        except Exception as exc:
            errors.append(f"earthkit: {exc}")
        try:
            from xr_diag.plotting import renderer_mpl

            fig = renderer_mpl.plot(
                data, kind=kind, title=title, vmin=vmin, vmax=vmax
            )
            note = (
                "rendered with the matplotlib/cartopy FALLBACK "
                f"(earthkit failed: {errors[0][:200]}). Vector arrows are "
                "NOT magnitude-coloured on this backend."
            )
            return _fig_png(fig), note
        except Exception as exc:
            errors.append(f"matplotlib/cartopy: {exc}")
        raise RuntimeError(" | ".join(errors))
    finally:
        for num in set(plt.get_fignums()) - before:
            try:
                plt.close(num)
            except Exception:
                pass


def _save_gif(png_list, path, duration=250):
    """Assemble PNG bytes into a looping GIF file (pure, testable)."""
    import io
    import os

    from PIL import Image as PILImage

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    frames = [PILImage.open(io.BytesIO(p)) for p in png_list]
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
    )
    return path


def _frame_renderer(sample, **kw):
    """Seam for tests: the figure-reuse FrameRenderer (renderer_earthkit)."""
    from xr_diag.plotting.renderer_earthkit import FrameRenderer

    return FrameRenderer(sample, **kw)


def _probe_renderer(field, kind, cmap, domain, vmin, vmax):
    """Build + validate the figure-reuse renderer for an animation setup."""
    n = field.sizes["time"]
    if kind in ("quiver", "barbs"):
        mags = []
        for i in range(n):
            s = field.isel(time=i)
            u = np.asarray(s.isel(uv=0).values, dtype="float64")
            v = np.asarray(s.isel(uv=1).values, dtype="float64")
            m = np.sqrt(u * u + v * v)
            mags.append(
                float(np.nanmax(m)) if m.size and np.isfinite(m).any() else 0.0
            )
        i0 = int(np.argmax(mags))
    else:
        i0 = 0
    sample = field.isel(time=i0).squeeze()
    fr = None
    try:
        fr = _frame_renderer(
            sample, kind=kind, cmap=cmap, domain=domain, vmin=vmin, vmax=vmax
        )
        fr.render(sample)
        return fr
    except Exception:
        if fr is not None:
            try:
                fr.close()
            except Exception:
                pass
        return None


def _parallel_client():
    """An active EXTERNAL dask distributed client usable for PROCESS- parallel frame rendering, or ``(None, reason)``."""
    try:
        from distributed import get_client

        client = get_client()
    except Exception:
        return None, (
            "no external dask Client detected — connect one (e.g. "
            "Client(processes=True) here, or Client('tcp://scheduler:"
            "8786'), or set DASK_SCHEDULER_ADDRESS); rendering in-kernel"
        )
    cluster = getattr(client, "cluster", None)
    if cluster is not None and getattr(cluster, "processes", True) is False:
        return None, (
            "the detected client is threads-only (processes=False) — unsafe "
            "for rendering; connect a process-mode cluster instead"
        )
    return client, ""


async def _parallel_frames(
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
    """Render the frame MAPS on a dask distributed cluster."""
    from distributed import as_completed

    from xr_diag.plotting import renderer_earthkit as rek

    n = field.sizes["time"]
    steps = [field.isel(time=i).squeeze() for i in range(n)]
    futures = client.map(
        rek.render_frame_parallel,
        steps,
        list(titles),
        kind=kind,
        cmap=cmap,
        domain=domain,
        vmin=vmin,
        vmax=vmax,
        scale=scale,
    )
    order = {f.key: i for i, f in enumerate(futures)}
    out = [None] * n
    done = 0
    for fut in as_completed(futures):
        await asyncio.sleep(0)
        if should_stop is not None and should_stop():
            for f in futures:
                try:
                    if not f.done():
                        f.cancel()
                except Exception:
                    pass
            return None
        i = order[fut.key]
        try:
            out[i] = fut.result()
        except Exception as exc:
            out[i] = (b"", f"worker raised: {type(exc).__name__}: {exc}")
        done += 1
        if progress is not None:
            progress(done, n)
    return out


def _compute_route_note():
    """Status hint: where a one-off compute runs RIGHT NOW."""
    try:
        from distributed import get_client

        client = get_client()
    except Exception:
        return (
            "in-kernel; connect Client(processes=True) to parallelise "
            "the per-column products"
        )
    cluster = getattr(client, "cluster", None)
    if cluster is not None and getattr(cluster, "processes", True) is False:
        return (
            "threads-only dask client detected — no speedup for the "
            "per-column products; connect a process-mode cluster"
        )
    return "distributed over the external dask cluster"


def _block_slice(chunks, idx):
    """Output-array slice of dask block ``idx`` for a chunked array."""
    return tuple(
        slice(sum(c[:i]), sum(c[: i + 1])) for c, i in zip(chunks, idx)
    )


def _load_progressive(field, prog):
    """Materialise a dask-backed field BLOCK BY BLOCK, ticking progress into ``prog`` (``{"done", "total"}``) — the one-off parcel compute can take minutes and a bare "computing …" leaves the user blind (report #22)."""
    import dask
    import dask.array as darray

    d = getattr(field, "data", None)
    if not isinstance(d, darray.Array):
        return field.load()
    try:
        indices = list(np.ndindex(*d.numblocks))
        blocks = [d.blocks[idx] for idx in indices]
    except Exception:
        return field.load()
    if len(blocks) <= 1:
        return field.load()
    prog["total"] = len(blocks)
    prog["done"] = 0
    client = None
    try:
        from distributed import get_client

        client = get_client()
    except Exception:
        client = None
    if client is not None:
        futs = client.compute(blocks)
        for f in futs:
            f.add_done_callback(
                lambda _f: prog.__setitem__(
                    "done", int(prog.get("done", 0)) + 1
                )
            )
        results = client.gather(futs)
    else:
        results = []
        batch = max(1, len(blocks) // 16)
        for i in range(0, len(blocks), batch):
            results.extend(dask.compute(*blocks[i : i + batch]))
            prog["done"] = min(len(results), prog["total"])
    out = np.empty(d.shape, dtype=d.dtype)
    for idx, res in zip(indices, results):
        out[_block_slice(d.chunks, idx)] = res
    return field.copy(data=out)


def _vertical_dim(data):
    for d in _VERTICAL_DIMS:
        if d in data.dims:
            return d
    return None


def _default_level_index(coord):
    """Index of the level nearest 850 hPa, unit-aware (hPa vs Pa coords)."""
    try:
        vals = np.asarray(coord.values, dtype="float64")
        units = str(coord.attrs.get("units", "") or "").strip().lower()
        target = (
            85000.0
            if (
                units in ("pa", "pascal", "pascals")
                or np.nanmedian(np.abs(vals)) > 10000
            )
            else 850.0
        )
        return int(np.nanargmin(np.abs(vals - target)))
    except Exception:
        return 0


def _level_label(coord, i):
    v = coord.values[i]
    units = str(coord.attrs.get("units", "") or "").strip()
    try:
        return f"{float(v):g} {units}".strip()
    except Exception:
        return f"{v} {units}".strip()


def _time_label(coord, i):
    try:
        if np.issubdtype(coord.dtype, np.datetime64):
            import pandas as pd

            return pd.Timestamp(coord.values[i]).strftime("%Y-%m-%d %H:%M")
    except Exception:
        pass
    return f"step {i}"


def _error_box(text):
    return f'<div class="xrdb-error">{_html.escape(str(text)[:400])}</div>'


_DOMAIN_BBOX = {
    "Global": (-180, 180, -90, 90),
    "Europe": (-30, 60, 30, 75),
    "Central Europe": (-5, 35, 35, 60),
    "Northeast Europe": (5, 60, 40, 75),
    "Northwest Europe": (-25, 25, 40, 72),
    "Southeast Europe": (5, 55, 25, 55),
    "Southwest Europe": (-25, 30, 25, 55),
    "Mediterranean": (-20, 50, 20, 52),
    "Denmark": (3, 17, 50, 62),
    "Ireland": (-16, -2, 48, 60),
    "Svalbard": (0, 45, 70, 85),
    "Africa": (-30, 65, -45, 42),
    "Antarctic": (-180, 180, -90, -55),
    "Arctic": (-180, 180, 55, 90),
    "Asia": (25, 180, -12, 85),
    "Oceania": (85, 180, -55, 10),
    "North Atlantic": (-80, 15, 10, 75),
    "North America": (-175, -50, 5, 80),
    "South America": (-90, -25, -65, 20),
    "Contiguous United States": (-130, -60, 20, 52),
}

_EK_BBOX = {}


def _ek_domain_bbox(name):
    """The named domain's REAL lat/lon bounding box via earthkit-plots, or None when earthkit is unavailable or the resolution fails (the caller then falls back to the approximate table — headless runs, the unit-test fakes, any import or resolution error)."""
    try:
        from earthkit.plots.geography import domains

        d = domains.Domain.from_string(name)
        bbox = getattr(d, "bbox", None)
        if bbox is None:
            return None
        bounds = bbox.to_latlon_bbox.to_cartopy_bounds()
        if any(b is None or not np.isfinite(b) for b in bounds):
            return None
        return tuple(float(b) for b in bounds)
    except Exception:
        return None


def _region_bbox(name):
    """The named domain's bounding box [lon0, lon1, lat0, lat1]: earthkit's OWN resolution when importable (GADI — the same bbox the map view uses, so the region statistics match the view exactly), the curated approximate table as the fallback."""
    if name not in _EK_BBOX:
        _EK_BBOX[name] = _ek_domain_bbox(name)
    if _EK_BBOX[name] is not None:
        return _EK_BBOX[name]
    return _DOMAIN_BBOX.get(name)


def _lon_overlaps(lo0, lo1, d0, d1, margin=5.0):
    """Lon-interval overlap, wrap-aware (tests the data range at 0/+360/-360 shifts so 0-360 grids compare correctly against -180..180 domain boxes)."""
    for shift in (0.0, -360.0, 360.0):
        a, b = lo0 + shift, lo1 + shift
        if not (b < d0 - margin or a > d1 + margin):
            return True
    return False


def _data_bbox(sel):
    """[lon0, lon1, lat0, lat1] of a slice's horizontal coords (None if absent)."""
    lon = sel.coords.get("lon", sel.coords.get("longitude"))
    lat = sel.coords.get("lat", sel.coords.get("latitude"))
    if lon is None or lat is None:
        return None
    lo = np.asarray(lon.values, dtype="float64")
    la = np.asarray(lat.values, dtype="float64")
    return (
        float(np.nanmin(lo)),
        float(np.nanmax(lo)),
        float(np.nanmin(la)),
        float(np.nanmax(la)),
    )


def _bboxes_disjoint(data_bbox, domain_bbox, margin=5.0):
    """True only when the data extent is CLEARLY outside the domain box (with a margin, and wrap-aware in longitude)."""
    lo0, lo1, la0, la1 = data_bbox
    do0, do1, da0, da1 = domain_bbox
    if not _lon_overlaps(lo0, lo1, do0, do1, margin):
        return True
    return la1 < da0 - margin or la0 > da1 + margin


def _region_subset(arr, name):
    """The sub-box of ``arr`` inside the named region's bounding box (the statistics describe what the map shows)."""
    if not name or name.startswith("Auto"):
        return arr, None
    box = _region_bbox(name)
    if box is None:
        return arr, None
    lon_dim = (
        "lon"
        if "lon" in arr.dims
        else ("longitude" if "longitude" in arr.dims else None)
    )
    lat_dim = (
        "lat"
        if "lat" in arr.dims
        else ("latitude" if "latitude" in arr.dims else None)
    )
    if lon_dim is None or lat_dim is None:
        return arr, None
    if lon_dim not in arr.coords or lat_dim not in arr.coords:
        return arr, None
    dbbox = _data_bbox(arr)
    if dbbox is None or _bboxes_disjoint(dbbox, box):
        return arr, None
    d0, d1, a0, a1 = box
    lon = np.asarray(arr.coords[lon_dim].values, dtype="float64")
    lat = np.asarray(arr.coords[lat_dim].values, dtype="float64")
    m_lon = np.zeros(lon.shape, dtype=bool)
    for shift in (0.0, -360.0, 360.0):
        m_lon |= (lon >= d0 + shift) & (lon <= d1 + shift)
    m_lat = (lat >= a0) & (lat <= a1)
    xi = np.flatnonzero(m_lon)
    yj = np.flatnonzero(m_lat)
    if xi.size == 0 or yj.size == 0:
        return arr, None
    return arr.isel({lon_dim: xi, lat_dim: yj}), name


def _stats_values_html(st):
    """The 10 summary statistics as two columns of label:value pairs."""

    def pair(label, value):
        return (
            f'<div class="xrdb-stat"><span class="xrdb-stat-k">{label}'
            f'</span><span class="xrdb-stat-v">{value}</span></div>'
        )

    n = st["n_valid"]
    cells = [
        pair("valid pts", f"{int(n):,}" if n is not None else "—"),
        pair("nan %", f"{st['nan_pct']:.2f}%"),
        pair("min", _fmt(st["min"])),
        pair("max", _fmt(st["max"])),
        pair("mean", _fmt(st["mean"])),
        pair("median", _fmt(st["median"])),
        pair("std", _fmt(st["std"])),
        pair("range", _fmt(st["range"])),
        pair("p10", _fmt(st["p10"])),
        pair("p90", _fmt(st["p90"])),
    ]
    return f'<div class="xrdb-grid">{"".join(cells)}</div>'


class MapStatsDashboard:
    """Map + statistics explorer: one cached field, one shared slice."""

    def __init__(self, ds):
        self.ds = ds
        self.insp = DatasetInspector(ds)
        self._cache = None
        self._cache_pid = None
        self._cache_issues = []
        self._cache_recipe = None
        self._cache_vrange = None
        self._ts_data = None
        self._ts_pid = None
        self._ts_lvl = None
        self._ts_region = None
        self._session = None
        self._busy = False
        self._stop_flag = False
        self._pending = None
        self._busy_phase = ""
        self._cache_tasks = {}
        self._progress = {}
        self._time_labels = []
        self._level_labels = []
        self._level_dim = None
        self._building = False
        self._build()
        self._update_kinds()
        self._wire()

    def _build(self):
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
        self.cmap_w = widgets.Dropdown(
            options=_CMAPS,
            value="turbo",
            description="Colormap:",
            layout=widgets.Layout(width="100%"),
        )
        self.region_w = widgets.Dropdown(
            options=["Auto (full extent)"] + _NAMED_DOMAINS,
            value="Auto (full extent)",
            description="Region:",
            layout=widgets.Layout(width="100%"),
        )
        self.time_w = widgets.Dropdown(
            options=[],
            description="Time:",
            layout=widgets.Layout(width="100%"),
        )
        self.play_w = widgets.Play(
            value=0,
            min=0,
            max=0,
            interval=250,
            description="Play",
            disabled=True,
            layout=widgets.Layout(width="100%"),
        )
        self.play_row = widgets.HBox(
            [self.play_w], layout=widgets.Layout(width="100%")
        )
        self.level_w = widgets.Dropdown(
            options=[],
            description="Level:",
            layout=widgets.Layout(width="100%"),
        )
        self.time_w.layout.display = "none"
        self.play_row.layout.display = "none"
        self.level_w.layout.display = "none"
        self.auto_w = widgets.Checkbox(value=True, description="Auto-refresh")
        self.para_w = widgets.Checkbox(
            value=True,
            description="Parallel frames (dask)",
            tooltip=(
                "ON by default: render Animate frame maps on an EXTERNAL "
                "dask cluster when one is detectable (create/connect it "
                "yourself — e.g. Client(processes=True) in the notebook or "
                "Client('tcp://scheduler:8786'); the dashboard NEVER "
                "creates a cluster, it only connects). Worker processes "
                "only — a threads-only client is refused. Without a "
                "usable client this silently falls back to in-kernel "
                "rendering (status line says why)."
            ),
        )
        self.dur_w = widgets.IntSlider(
            value=250,
            min=50,
            max=1000,
            step=50,
            description="Frame (ms):",
            layout=widgets.Layout(width="100%"),
        )
        self.btn = widgets.Button(description="Render", button_style="success")
        self.anim_btn = widgets.Button(
            description="Animate", button_style="info"
        )
        self.stop_btn = widgets.Button(
            description="Stop",
            button_style="danger",
            tooltip=(
                "Cancel the render/animation in progress. The current "
                "step finishes, then the dashboard returns to idle and "
                "accepts the next click. An interrupted one-off compute "
                "keeps running in the background and its result is "
                "reused by the next attempt."
            ),
            disabled=True,
        )
        self.btn_box = widgets.HBox(
            [self.btn, self.anim_btn, self.stop_btn],
            layout=widgets.Layout(width="100%"),
        )
        self.status_html = widgets.HTML()
        self.prog_bar = widgets.IntProgress(
            value=0,
            min=0,
            max=1,
            description="compute",
            bar_style="info",
            layout=widgets.Layout(width="100%", display="none"),
        )

        self.banner_html = widgets.HTML(self._banner_html())
        self.map_img = widgets.Image(
            format="png",
            layout=widgets.Layout(
                width="100%", height="560px", object_fit="contain"
            ),
        )
        self.map_note_html = widgets.HTML()
        self.map_err_html = widgets.HTML()
        self.slice_html = widgets.HTML()
        self.stats_html = widgets.HTML(_HINT)
        self.stats_acc = widgets.Accordion(
            children=[self.stats_html], titles=("statistics",)
        )
        self.stats_acc.selected_index = 0
        self._stats_autocollapse = True
        img_layout = dict(width="100%", height="195px", object_fit="contain")
        self.hist_img = widgets.Image(
            format="png", layout=widgets.Layout(**img_layout)
        )
        self.zonal_img = widgets.Image(
            format="png", layout=widgets.Layout(**img_layout)
        )
        self.ts_img = widgets.Image(
            format="png",
            layout=widgets.Layout(**img_layout, display="none"),
        )
        self.plots_box = widgets.VBox(
            [self.hist_img, self.zonal_img, self.ts_img],
            layout=widgets.Layout(width="100%"),
        )

    def _banner_html(self):
        sizes = " · ".join(f"{k}: {v}" for k, v in dict(self.ds.sizes).items())
        roles = self.insp.detected_roles()
        pid = self.product_w.value or ""
        return (
            '<div class="xrdb-header"><div class="t">xr-diag '
            "&middot; derived-variable explorer</div>"
            f'<div class="s">dataset: {len(self.ds.data_vars)} vars &middot; '
            f"{sizes} &middot; {len(roles)} roles bound &middot; "
            f"{len(self.insp.available_products())} products available</div>"
            f'<div class="p">{_html.escape(str(pid))}</div></div>'
        )

    def _info_html(self):
        roles = sorted(self.insp.detected_roles().items())
        role_rows = "".join(
            f'<span style="color:#16a34a">&#10003;</span> {r} '
            f"<small>({a.name})</small> &middot; "
            for r, a in roles
        )
        amb = getattr(self.insp, "ambiguities", [])
        amb_rows = "".join(
            f'<span style="color:#b45309">&#9888;</span> {a["role"]} '
            f"<small>({a['reason']})</small><br>"
            for a in amb
        )
        rep = self.insp.report()
        missing = [
            (pid, info["missing"])
            for pid, info in sorted(rep.items())
            if info["status"] == "needs_input"
        ]
        miss_rows = "".join(
            f'<span style="color:#b91c1c">&#10007;</span> <b>{pid}</b> '
            f"<small>({m})</small><br>"
            for pid, m in missing
        )
        return (
            '<div style="font-size:12px;line-height:1.7;">'
            f"<b>Detected roles ({len(roles)}):</b><br>{role_rows or 'none'}<br>"
            f"<b>Ambiguous (refused):</b><br>{amb_rows or 'none'}<br>"
            f"<b>Not available ({len(missing)}):</b><br>{miss_rows or 'none'}"
            "</div>"
        )

    def _wire(self):
        self.product_w.observe(self._on_product, names="value")
        for w in (
            self.kind_w,
            self.cmap_w,
            self.region_w,
            self.time_w,
            self.level_w,
        ):
            w.observe(self._on_view_change, names="value")
        self.btn.on_click(self._on_button)
        self.anim_btn.on_click(self._on_animate)
        self.stop_btn.on_click(self._on_stop)
        self.play_w.observe(self._on_play, names="value")
        self.dur_w.observe(self._on_dur, names="value")

    def _update_kinds(self, change=None):
        pid = self.product_w.value
        if pid and pid in self.insp.recipes:
            kinds = list(self.insp.plot_options(pid))
            self.kind_w.options = kinds
            self.kind_w.value = kinds[0] if kinds else None

    def _on_product(self, change=None):
        self._session = None
        self.play_w.disabled = True
        self._building = True
        try:
            self._update_kinds()
        finally:
            self._building = False
        if self.auto_w.value:
            self._refresh()

    def _on_view_change(self, change=None):
        if self._building:
            return
        owner = change.get("owner") if isinstance(change, dict) else None
        if (
            self._cache is not None
            and "time" in self._cache.dims
            and self.time_w.value is not None
            and self.play_w.value != self.time_w.value
        ):
            self.play_w.value = int(self.time_w.value)
        if owner is self.time_w and self._serve_from_session():
            return
        if self._busy and owner is self.time_w:
            return
        if (
            self._session is not None
            and owner is not None
            and owner is not self.time_w
        ):
            self._session = None
            self.play_w.disabled = True
        if not self.auto_w.value:
            return
        self._refresh()

    def _on_play(self, change):
        """Play head moved: step the Time selector — its observer chain then advances the map AND every statistic together (one data source, one slice; inside a session the prepared assets flip instantly)."""
        if (
            self._building
            or self._cache is None
            or "time" not in self._cache.dims
        ):
            return
        v = int(change.get("new") or 0)
        if (
            0 <= v < self._cache.sizes["time"]
            and int(self.time_w.value or 0) != v
        ):
            self.time_w.value = v

    def _on_dur(self, change=None):
        self.play_w.interval = max(50, int(self.dur_w.value))

    def _on_button(self, _):
        self._session = None
        self.play_w.disabled = True
        self._refresh()

    def _on_animate(self, _):
        """Schedule the unified animation pre-render (see ``_task_animate``)."""
        self._start_task(self._task_animate(), "animate")

    def _on_stop(self, _):
        """Cooperative cancel: raise the flag; the running task abandons itself at its next checkpoint (frame boundary, parallel-frame completion, or right after the one-off compute)."""
        if not self._busy or self._stop_flag:
            return
        self._stop_flag = True
        self.stop_btn.disabled = True
        msg = "stopping — cancelling at the next checkpoint"
        if self._busy_phase == "compute":
            msg += (
                " (the one-off compute keeps running in the background; "
                "its result is kept and reused)"
            )
        self._set_status(msg + " …", warn=True)

    def _start_task(self, coro, kind):
        """Run a render/animate task."""
        if self._busy:
            self._stop_flag = True
            self._pending = kind
            coro.close()
            self._set_status(
                "cancelling the current render for the new request …",
                warn=True,
            )
            return
        self._busy = True
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is None:
            asyncio.run(coro)
        else:
            loop.create_task(coro)

    def _enter_busy(self):
        """Idle -> busy: freeze the action buttons, arm Stop."""
        self._busy = True
        self._stop_flag = False
        self._busy_phase = ""
        self.btn.disabled = True
        self.anim_btn.disabled = True
        self.play_w.disabled = True
        self.stop_btn.disabled = False

    def _exit_busy(self):
        """Busy -> idle: re-arm Render/Animate, disarm Stop (▶ is set by the outcome branches — only a successful Animate enables it) and hide the progress bar (every task end, whatever the outcome)."""
        self._busy = False
        self._busy_phase = ""
        self.btn.disabled = False
        self.anim_btn.disabled = False
        self.stop_btn.disabled = True
        self._set_progress(0, 0)

    async def _run_pending(self):
        """After a task exits: run the request that interrupted it."""
        kind = self._pending
        self._pending = None
        if kind == "animate":
            await self._task_animate()
        elif kind == "render":
            await self._task_render()

    def _view_signature(self):
        """The control values a pre-rendered session must still match (time excluded — a session serves ANY step)."""
        return (
            self.product_w.value,
            None if self.level_w.value is None else int(self.level_w.value),
            self.kind_w.value,
            self.cmap_w.value,
            self.region_w.value,
        )

    async def _task_render(self):
        """The static render path (the former ``_refresh`` body), stop-aware: the one-off compute runs in a worker thread while this coroutine polls it, so Stop is honoured even during a multi-minute cape compute — the compute finishes in the background and its result is memoised for the next attempt."""
        self._enter_busy()
        try:
            pid = self.product_w.value
            if not pid or pid not in self.insp.recipes:
                self._set_status("no product selected", warn=True)
                return
            t0 = _time.perf_counter()
            try:
                ok = await self._ensure_cache_async(pid)
            except Exception as exc:
                self._set_status(f"compute failed: {exc}", error=True)
                return
            if not ok:
                self._set_status(
                    "render cancelled — the one-off compute keeps running "
                    "in the background; its result is reused by the next "
                    "attempt",
                    warn=True,
                )
                return
            if self._stop_flag:
                self._set_status(
                    "render cancelled — Render/Animate accept the next click",
                    warn=True,
                )
                return
            self._busy_phase = "render"
            try:
                sel = self._current_slice(self._cache)
                arr, is_vector = self._stats_array(sel, self._cache_recipe)
                self._render_stats(pid, arr)
                if self._stop_flag:
                    self._set_status(
                        "render cancelled — Render/Animate accept the "
                        "next click",
                        warn=True,
                    )
                    return
                self._render_map(sel)
                self.slice_html.value = self._slice_html(sel)
                self.banner_html.value = self._banner_html()
                self._set_status(
                    f"rendered {pid} in {_time.perf_counter() - t0:.1f} s"
                )
            except Exception as exc:
                self._set_status(f"failed: {exc}", error=True)
        finally:
            self._exit_busy()
            await self._run_pending()

    async def _task_animate(self):
        """The unified animation mode (the Animate button's task): pre-render every time step of the current setup — map AND the full statistics bundle — into an in-memory session, and export the GIF file."""
        self._enter_busy()
        fast = None
        try:
            pid = self.product_w.value
            if not pid or pid not in self.insp.recipes:
                self._set_status("no product selected", warn=True)
                return
            t_cache0 = _time.perf_counter()
            try:
                ok = await self._ensure_cache_async(pid)
            except Exception as exc:
                self._set_status(f"compute failed: {exc}", error=True)
                return
            t_cache = _time.perf_counter() - t_cache0
            if not ok:
                self._set_status(
                    "animation cancelled — the one-off compute keeps "
                    "running in the background; its result is reused by "
                    "the next attempt",
                    warn=True,
                )
                return
            if self._stop_flag:
                self._set_status(
                    "animation cancelled — Animate accepts the next click",
                    warn=True,
                )
                return
            sig = self._view_signature()
            data = self._cache
            if "time" not in data.dims or data.sizes["time"] < 2:
                self._set_status(
                    "nothing to animate: this product has fewer than 2 "
                    "time steps",
                    warn=True,
                )
                return
            idx = {}
            if self._level_dim and self.level_w.value is not None:
                idx[self._level_dim] = int(self.level_w.value)
            field = data.isel(**idx) if idx else data
            field = field.squeeze()
            kind = self.kind_w.value or "contourf"
            if "uv" in field.dims and kind not in _VECTOR_KINDS:
                kind = "quiver"
            domain, note = self._domain_choice(field)
            vmin, vmax = self._color_range()
            n = field.sizes["time"]
            titles = self._frame_titles(n)
            t0 = _time.perf_counter()
            session = {
                "n": n,
                "pid": pid,
                "map": [],
                "stats": [],
                "hist": [],
                "zonal": [],
                "ts": [],
                "slice": [],
            }
            self._busy_phase = "frames"
            fb_note = ""
            plan_note = ""
            par_results = None
            fast = _probe_renderer(
                field, kind, self.cmap_w.value, domain, vmin, vmax
            )
            if self._stop_flag:
                self._set_status(
                    "animation cancelled before the first frame — Animate "
                    "accepts the next click",
                    warn=True,
                )
                return
            if self.para_w.value:
                if fast is None:
                    plan_note = (
                        "parallel skipped: figure-reuse unavailable for "
                        "this kind"
                    )
                else:
                    client, gate = _parallel_client()
                    if client is None:
                        plan_note = f"parallel skipped: {gate}"
                    else:
                        try:
                            par = _parallel_frames(
                                client,
                                field,
                                titles,
                                kind=kind,
                                cmap=self.cmap_w.value,
                                domain=domain,
                                vmin=vmin,
                                vmax=vmax,
                                scale=fast.quiver_scale,
                                progress=lambda d, t: (
                                    self._set_status(
                                        f"rendering frames on the dask "
                                        f"cluster {d}/{t} …"
                                    ),
                                    self._set_progress(d, t, "frames"),
                                ),
                                should_stop=lambda: self._stop_flag,
                            )
                            if inspect.isawaitable(par):
                                par = await par
                            par_results = par
                        except Exception as exc:
                            par_results = None
                            plan_note = (
                                f"parallel failed: {type(exc).__name__}: "
                                f"{exc} — rendered serially"
                            )
            for i in range(n):
                await asyncio.sleep(0)
                if self._stop_flag:
                    done_n = len(session["map"])
                    where = (
                        f"after {done_n} of {n} frames"
                        if done_n
                        else "before the first frame"
                    )
                    self._set_status(
                        f"animation cancelled {where} — Animate accepts "
                        "the next click",
                        warn=True,
                    )
                    return
                if par_results is not None:
                    self._set_status(f"assembling step {i + 1}/{n} …")
                else:
                    self._set_status(f"pre-rendering step {i + 1}/{n} …")
                self._set_progress(i + 1, n, "frames")
                step = field.isel(time=i).squeeze()
                png = fb = None
                if par_results is not None:
                    png, fb = par_results[i]
                    if fb:
                        png = None
                if png is None and fast is not None:
                    try:
                        png = fast.render(step, title=titles[i])
                    except Exception:
                        fast.close()
                        fast = None
                if png is None:
                    png, fb = _map_png(
                        step,
                        kind=kind,
                        title=titles[i],
                        cmap=self.cmap_w.value,
                        domain=domain,
                        vmin=vmin,
                        vmax=vmax,
                    )
                if fb and not fb_note:
                    fb_note = fb
                arr, _is_vector = self._stats_array(step, self._cache_recipe)
                a = self._stats_assets(pid, arr, i_time=i)
                session["map"].append(png)
                session["stats"].append(a["html"])
                session["hist"].append(a["hist"] or b"")
                session["zonal"].append(a["zonal"] or b"")
                session["ts"].append(a["ts"] or b"")
                session["slice"].append(self._slice_html(step, i=i))
                self.map_img.value = png
            if self._stop_flag:
                self._set_status(
                    f"animation cancelled after {n} of {n} frames — "
                    "Animate accepts the next click",
                    warn=True,
                )
                return
            if self._view_signature() != sig:
                self._set_status(
                    "settings changed during the pre-render — session "
                    "discarded; Animate again to rebuild",
                    warn=True,
                )
                return
            session["notes"] = [x for x in (note, fb_note) if x]
            session["bar"] = a["bar"]
            gif = os.path.join("out", "anim", pid, "frame.gif")
            _save_gif(session["map"], gif, duration=self.dur_w.value)
            session["gif"] = gif
            self._session = session
            self.play_w.disabled = False
            self._serve_from_session()
            t_frames = _time.perf_counter() - t0
            msg = (
                f"pre-rendered {n} steps in {t_frames:.1f} s "
                f"(~{t_frames / n:.2f} s/frame, field {t_cache:.1f} s); "
                f"GIF saved to {gif} — press ▶ for smooth playback "
                "(any control change exits)"
            )
            if par_results is not None:
                msg += " [frames: dask cluster]"
            elif fast is not None:
                msg += " [frames: figure reuse]"
            if plan_note:
                msg += f" [{plan_note}]"
            self._set_status(msg)
        except Exception as exc:
            self._session = None
            self.play_w.disabled = True
            self._set_status(f"animate failed: {exc}", error=True)
        finally:
            if fast is not None:
                try:
                    fast.close()
                except Exception:
                    pass
            self._exit_busy()
            await self._run_pending()

    def _serve_from_session(self, i=None):
        """Serve a time step from the prepared session: the map and every statistic flip together with NO re-rendering."""
        s = self._session
        if s is None:
            return False
        if i is None:
            i = int(self.time_w.value or 0)
        if not (0 <= i < s["n"]):
            return False
        self.map_img.format = "png"
        self.map_img.value = s["map"][i]
        self.map_note_html.value = self._notes_html(*s.get("notes", ()))
        self.map_err_html.value = ""
        self.stats_html.value = s["stats"][i]
        self._note_stats_shown(s.get("bar"))
        self.hist_img.value = s["hist"][i]
        self.zonal_img.value = s["zonal"][i]
        self.zonal_img.layout.display = "" if s["zonal"][i] else "none"
        self.ts_img.value = s["ts"][i]
        self.ts_img.layout.display = "" if s["ts"][i] else "none"
        self.slice_html.value = s["slice"][i]
        self._set_status(
            f"session step {i + 1}/{s['n']} (pre-rendered; ▶ to play, "
            "any control change exits)"
        )
        return True

    def _frame_titles(self, n):
        """Per-frame captions: product · time label · level (baked into the animation frames so each GIF frame carries its own timestamp)."""
        pid = str(self.product_w.value)
        lvl = ""
        if self._level_dim and self.level_w.value is not None:
            j = int(self.level_w.value)
            if self._level_labels:
                lvl = f" · level: {self._level_labels[j]}"
        out = []
        for i in range(n):
            t = (
                self._time_labels[i]
                if i < len(self._time_labels)
                else f"step {i}"
            )
            out.append(f"{pid} · {t}{lvl}")
        return out

    def _compute_field(self, pid):
        """The one-off heavy compute (runs in a WORKER THREAD): lazy recipe evaluation + materialisation."""
        prog = {"done": 0, "total": 0}
        self._progress[pid] = prog
        try:
            return _load_progressive(self.insp.compute(pid), prog)
        finally:
            if prog.get("total"):
                prog["done"] = prog["total"]

    def _install_cache(self, pid, data):
        """Adopt a freshly computed field (kernel thread only — the selector rebuild touches widgets)."""
        try:
            issues = self.insp.validate_output(pid, out=data)
        except Exception as exc:
            issues = [f"range check failed: {exc}"]
        self._cache, self._cache_pid = data, pid
        self._cache_issues, self._cache_recipe = issues, self.insp.recipes[pid]
        self._cache_vrange = self._field_range(data)
        self._ts_pid = None
        self._rebuild_selectors(data)

    async def _ensure_cache_async(self, pid):
        """Stop-aware one-off compute."""
        if self._cache_pid == pid and self._cache is not None:
            return True
        task = self._cache_tasks.get(pid)
        route = _compute_route_note()
        if (
            task is None
            or task.cancelled()
            or (task.done() and task.exception() is not None)
        ):
            self._set_status(
                f"computing {pid} (one-off, {route}; "
                "column products may take a while) …"
            )
            task = asyncio.ensure_future(
                asyncio.to_thread(self._compute_field, pid)
            )
            self._cache_tasks[pid] = task
            self._set_progress(0, 1)
        self._busy_phase = "compute"
        last_done = -1
        while not task.done():
            await asyncio.wait({task}, timeout=0.1)
            if self._stop_flag:
                self._set_progress(0, 0)
                return False
            prog = self._progress.get(pid)
            if (
                prog is not None
                and prog.get("total")
                and prog.get("done", 0) != last_done
            ):
                last_done = prog["done"]
                self._set_progress(last_done, prog["total"])
                pct = 100 * last_done // prog["total"]
                self._set_status(
                    f"computing {pid} · {last_done}/{prog['total']} "
                    f"chunks ({pct}%) · {route} …"
                )
        self._set_progress(0, 0)
        self._install_cache(pid, task.result())
        return True

    def _field_range(self, data):
        """The product's fixed colour range: absolute min/max of the WHOLE cached field — the magnitude for vector products, i.e. the same array the statistics describe."""
        if "uv" in data.dims:
            arr = (data.isel(uv=0) ** 2 + data.isel(uv=1) ** 2) ** 0.5
        else:
            arr = data
        st = compute_stats(np.asarray(arr.values, dtype="float64"))
        if st["min"] is None:
            return None
        return (st["min"], st["max"])

    def _color_range(self):
        """(vmin, vmax) for every render of the current product: the fixed cached range, made symmetric around zero for diverging colormaps when the data straddles zero (readable divergence fields)."""
        vr = self._cache_vrange
        if vr is None:
            return None, None
        vmin, vmax = vr
        if self.cmap_w.value in _DIVERGING_CMAPS and vmin < 0 < vmax:
            v = max(abs(vmin), abs(vmax))
            return -v, v
        return vmin, vmax

    def _time_stats(self, data):
        """Per-time-step spatial mean / p10 / p90 of the stats-basis array (magnitude for vector products) — the data behind the time-series card."""
        if "time" not in data.dims or data.sizes["time"] < 2:
            return None
        if "uv" in data.dims:
            arr = (data.isel(uv=0) ** 2 + data.isel(uv=1) ** 2) ** 0.5
        else:
            arr = data
        vals = np.asarray(arr.values, dtype="float64")
        vals = np.moveaxis(vals, arr.dims.index("time"), 0)
        rest = vals.reshape(vals.shape[0], -1)
        per = [compute_stats(rest[i]) for i in range(rest.shape[0])]
        return {
            k: np.array(
                [s[k] if s[k] is not None else np.nan for s in per],
                dtype="float64",
            )
            for k in ("mean", "p10", "p90")
        }

    def _ts_for_level(self, region=None):
        """Time-series stats pinned to the CURRENTLY SELECTED LEVEL and REGION (the card must describe the same slice basis as the map and the values)."""
        if (
            self._cache is None
            or "time" not in self._cache.dims
            or self._cache.sizes["time"] < 2
        ):
            return None
        lvl = (
            int(self.level_w.value)
            if (self._level_dim and self.level_w.value is not None)
            else -1
        )
        region = region or None
        if (
            self._ts_pid != self._cache_pid
            or self._ts_lvl != lvl
            or self._ts_region != region
        ):
            field = self._cache
            if lvl >= 0:
                field = field.isel({self._level_dim: lvl})
            field, _ = _region_subset(field, region)
            self._ts_data = self._time_stats(field)
            self._ts_pid, self._ts_lvl = self._cache_pid, lvl
            self._ts_region = region
        return self._ts_data

    def _rebuild_selectors(self, data):
        self._building = True
        try:
            n = data.sizes.get("time")
            if n:
                coord = data.coords.get("time")
                labels = [
                    _time_label(coord, i) if coord is not None else f"step {i}"
                    for i in range(n)
                ]
                self.time_w.options = list(zip(labels, range(n)))
                if self.time_w.value is None or self.time_w.value >= n:
                    self.time_w.value = 0
                self._time_labels = labels
                self.play_w.max = n - 1
                if int(self.play_w.value or 0) >= n:
                    self.play_w.value = int(self.time_w.value or 0)
                self.time_w.layout.display = ""
                self.play_row.layout.display = ""
            else:
                self.time_w.options = []
                self.time_w.layout.display = "none"
                self.play_row.layout.display = "none"
                self._time_labels = []
            vdim = _vertical_dim(data)
            if vdim:
                coord = data.coords.get(vdim)
                n = data.sizes[vdim]
                labels = [_level_label(coord, i) for i in range(n)]
                self.level_w.options = list(zip(labels, range(n)))
                if self.level_w.value is None or self.level_w.value >= n:
                    self.level_w.value = (
                        _default_level_index(coord) if coord is not None else 0
                    )
                self._level_dim, self._level_labels = vdim, labels
                self.level_w.layout.display = ""
            else:
                self.level_w.options = []
                self.level_w.layout.display = "none"
                self._level_dim, self._level_labels = None, []
        finally:
            self._building = False

    def _current_slice(self, data):
        idx = {}
        if "time" in data.dims and self.time_w.value is not None:
            idx["time"] = int(self.time_w.value)
        if self._level_dim and self.level_w.value is not None:
            idx[self._level_dim] = int(self.level_w.value)
        sel = data.isel(**idx) if idx else data
        return sel.squeeze()

    def _stats_array(self, sel, recipe):
        """The array the statistics describe: the field itself, or the wind magnitude for vector products (uv dim) — same slice either way."""
        units = recipe.produces.units or ""
        if "uv" in sel.dims:
            mag = (sel.isel(uv=0) ** 2 + sel.isel(uv=1) ** 2) ** 0.5
            name = f"{recipe.produces.name} magnitude"
            arr = mag.rename(name).assign_attrs(units=units)
            return arr.load(), True
        arr = sel.rename(recipe.produces.name or sel.name or "field")
        arr = arr.assign_attrs(units=units)
        return arr.load(), False

    def _refresh(self, change=None):
        """(Re-)render the current selection — schedules the stoppable render task (runs synchronously when no event loop is active: the headless driver and tests see the render complete before this returns)."""
        if self._building:
            return
        self._start_task(self._task_render(), "render")

    def _stats_assets(self, pid, arr, i_time=None):
        """The per-slice statistics bundle: the values card HTML (styled title + range badges + label:value pairs) PLUS the plain-text bar for the collapsible's always-visible header, histogram PNG, zonal PNG (None without lon), time-series PNG (None without a time axis)."""
        recipe = self._cache_recipe
        arr, region = _region_subset(arr, self.region_w.value)
        st = compute_stats(arr.values)
        units = arr.attrs.get("units") or ""
        name = getattr(arr, "name", None) or pid
        vr = recipe.valid_range
        if vr is None:
            badge = (
                '<span class="xrdb-badge xrdb-badge-none">no declared '
                "range</span>"
            )
        elif self._cache_issues:
            badge = (
                f'<span class="xrdb-badge xrdb-badge-warn"'
                f' title="checked over the full cached field">'
                f"&#9888; outside declared range "
                f"[{_fmt(vr[0])}, {_fmt(vr[1])}]</span>"
            )
        else:
            badge = (
                f'<span class="xrdb-badge xrdb-badge-ok"'
                f' title="checked over the full cached field">'
                f"&#10003; within declared range "
                f"[{_fmt(vr[0])}, {_fmt(vr[1])}]</span>"
            )
        if (
            vr is not None
            and st["min"] is not None
            and (st["min"] < vr[0] or st["max"] > vr[1])
        ):
            badge += (
                '<span class="xrdb-badge xrdb-badge-warn">'
                "&#9888; this slice exceeds the declared range</span>"
            )
        head = (
            f'<div class="xrdb-stat-title">{_html.escape(str(name))} '
            f'<span class="xrdb-units">[{_html.escape(units)}]</span>'
            f"</div>{badge}"
        )
        base = f"{name} [{units}]" if units else str(name)
        if vr is None:
            bar = f"{base} · no declared range"
        elif self._cache_issues:
            bar = f"{base} · ⚠ outside declared range [{_fmt(vr[0])}, {_fmt(vr[1])}]"
        else:
            bar = f"{base} · ✓ within declared range [{_fmt(vr[0])}, {_fmt(vr[1])}]"
        if region:
            bar = f"{bar} · region: {region}"
        html_out = (
            f'<div class="xrdb-card">{head}{_stats_values_html(st)}</div>'
        )
        hist = None
        try:
            hist = _hist_png(
                np.asarray(arr.values, dtype="float64"), units, name
            )
        except Exception:
            hist = None
        zonal = None
        try:
            zonal = _zonal_png(arr, units)
        except Exception:
            zonal = None
        ts_png = None
        ts = self._ts_for_level(region)
        if ts is not None:
            try:
                i = (
                    int(i_time)
                    if i_time is not None
                    else int(self.time_w.value or 0)
                )
                ts_png = _timeseries_png(ts, i, self._time_labels, units)
            except Exception:
                ts_png = None
        return {
            "html": html_out,
            "bar": bar,
            "hist": hist,
            "zonal": zonal,
            "ts": ts_png,
            "min": st["min"],
            "max": st["max"],
        }

    def _note_stats_shown(self, bar):
        """Called whenever real statistics land (live render or session serve): keep the collapsible's bar in sync with the product and collapse the values ONCE — the first display swaps the hint for the charts-first layout; afterwards the open/closed choice is the user's and survives every later flip."""
        if bar:
            self.stats_acc.titles = (bar,)
        if self._stats_autocollapse:
            self._stats_autocollapse = False
            self.stats_acc.selected_index = None

    def _render_stats(self, pid, arr):
        a = self._stats_assets(pid, arr)
        self.stats_html.value = a["html"]
        self._note_stats_shown(a["bar"])
        if a["hist"] is not None:
            self.hist_img.value = a["hist"]
        else:
            self.hist_img.value = b""
        if a["zonal"] is not None:
            self.zonal_img.value = a["zonal"]
            self.zonal_img.layout.display = ""
        else:
            self.zonal_img.value = b""
            self.zonal_img.layout.display = "none"
        if a["ts"] is not None:
            self.ts_img.value = a["ts"]
            self.ts_img.layout.display = ""
        else:
            self.ts_img.value = b""
            self.ts_img.layout.display = "none"

    def _domain_choice(self, field):
        """(domain, note_html): the selected region unless it has no overlap with the field's extent — then None (full extent) + an amber note."""
        if self.region_w.value.startswith("Auto"):
            return None, ""
        name = self.region_w.value
        dbbox = _region_bbox(name)
        sbbox = _data_bbox(field)
        if dbbox and sbbox and _bboxes_disjoint(sbbox, dbbox):
            note = (
                f"region '{name}' has no overlap with the data extent "
                f"(lon {sbbox[0]:g}..{sbbox[1]:g}, "
                f"lat {sbbox[2]:g}..{sbbox[3]:g}); showing the full "
                "extent instead"
            )
            return None, note
        return name, ""

    def _render_map(self, sel):
        kind = self.kind_w.value or "contourf"
        if "uv" in sel.dims and kind not in _VECTOR_KINDS:
            kind = "quiver"
        domain, note = self._domain_choice(sel)
        vmin, vmax = self._color_range()
        try:
            self.map_img.format = "png"
            png, fb_note = _map_png(
                sel,
                kind=kind,
                title=self._caption_text(),
                cmap=self.cmap_w.value,
                domain=domain,
                vmin=vmin,
                vmax=vmax,
            )
            self.map_img.value = png
            self.map_note_html.value = self._notes_html(note, fb_note)
            self.map_err_html.value = ""
        except Exception as exc:
            self.map_img.value = b""
            self.map_err_html.value = _error_box(f"map render failed — {exc}")

    @staticmethod
    def _notes_html(*notes):
        """Join the (possibly empty) amber notes for the map pane."""
        chips = [
            f'<div class="xrdb-note">{_html.escape(n)}</div>'
            for n in notes
            if n
        ]
        return "".join(chips)

    def _caption_text(self):
        parts = [str(self.product_w.value)]
        if self._cache is not None and "time" in self._cache.dims:
            i = int(self.time_w.value or 0)
            parts.append(
                f"time: {self._time_labels[i]}"
                if self._time_labels
                else f"time index {i}"
            )
        if self._level_dim:
            j = int(self.level_w.value or 0)
            parts.append(f"level: {self._level_labels[j]}")
        return " · ".join(parts)

    def _slice_html(self, sel, i=None):
        shape = " × ".join(str(s) for s in sel.shape) or "scalar"
        rng = ""
        vmin, vmax = self._color_range()
        if vmin is not None:
            rng = (
                f" &middot; color range {_fmt(vmin)}..{_fmt(vmax)}"
                " (fixed per product)"
            )
        caption = self._caption_text() if i is None else self._caption_for(i)
        return (
            f'<div class="xrdb-slice">{_html.escape(caption)}'
            f" &middot; shape ({shape}){rng}</div>"
        )

    def _caption_for(self, i):
        """Caption for session step i (product · time: label · level)."""
        pid = str(self.product_w.value)
        t = self._time_labels[i] if i < len(self._time_labels) else f"step {i}"
        lvl = ""
        if (
            self._level_dim
            and self.level_w.value is not None
            and self._level_labels
        ):
            lvl = f" · level: {self._level_labels[int(self.level_w.value)]}"
        return f"{pid} · time: {t}{lvl}"

    def _set_status(self, text, error=False, warn=False):
        cls = "xrdb-status"
        if error:
            cls += " xrdb-status-error"
        elif warn:
            cls += " xrdb-status-warn"
        self.status_html.value = (
            f'<div class="{cls}">{_html.escape(text)}</div>'
        )

    def _set_progress(self, done, total, desc="compute"):
        """Drive the one-off-compute / frame pre-render progress bar (kernel thread only — called from the _ensure_cache_async poll and the animate frame loops; ``total`` of 0 hides it)."""
        if total:
            self.prog_bar.max = int(total)
            self.prog_bar.value = min(int(done), int(total))
            self.prog_bar.description = desc
            self.prog_bar.layout.display = ""
        else:
            self.prog_bar.layout.display = "none"

    def controls(self):
        """The left-panel control widgets."""
        return widgets.VBox(
            [
                self.product_w,
                self.kind_w,
                self.cmap_w,
                self.region_w,
                self.time_w,
                self.level_w,
                self.auto_w,
                self.dur_w,
                self.para_w,
                self.play_row,
                self.btn_box,
                self.status_html,
                self.prog_bar,
            ],
            layout=widgets.Layout(width="100%"),
        )

    def info(self):
        """Dataset info (roles / ambiguous / not-available) as a full-width footer Accordion BELOW the panes."""
        body = widgets.Box(
            [widgets.HTML(self._info_html())],
            layout=widgets.Layout(
                max_height="500px", overflow="hidden auto", padding="0 6px 0 0"
            ),
        )
        acc = widgets.Accordion(children=[body], titles=("Dataset info",))
        acc.selected_index = None
        return acc

    def map_pane(self):
        return widgets.VBox(
            [
                self.map_img,
                self.slice_html,
                self.map_note_html,
                self.map_err_html,
            ],
            layout=widgets.Layout(
                border="1px solid #e2e8f0",
                padding="6px 10px",
                margin="4px 0",
                flex="1 1 auto",
            ),
        )

    def stats_pane(self):
        return widgets.VBox(
            [self.stats_acc, self.plots_box],
            layout=widgets.Layout(
                border="1px solid #e2e8f0",
                padding="6px 10px",
                margin="4px 0",
                flex="1 1 auto",
                max_height="640px",
                overflow="hidden auto",
            ),
        )

    def display(self):
        """Wire (once) and show the three-pane dashboard."""
        from IPython.display import display

        display(widgets.HTML(_CSS))
        left = widgets.VBox(
            [
                widgets.HTML('<div class="xrdb-cardtitle">Controls</div>'),
                self.controls(),
            ],
            layout=widgets.Layout(width="310px", margin="4px 6px 4px 0"),
        )
        center = widgets.VBox(
            [
                widgets.HTML('<div class="xrdb-cardtitle">Map</div>'),
                self.map_pane(),
            ],
            layout=widgets.Layout(
                flex="1 1 auto", min_width="360px", margin="4px 0"
            ),
        )
        right = widgets.VBox(
            [
                widgets.HTML('<div class="xrdb-cardtitle">Statistics</div>'),
                self.stats_pane(),
            ],
            layout=widgets.Layout(width="480px", margin="4px 0 4px 6px"),
        )
        row = widgets.HBox(
            [left, center, right],
            layout=widgets.Layout(width="100%"),
        )
        outer = widgets.VBox(
            [self.banner_html, row, self.info()],
            layout=widgets.Layout(width="100%"),
        )
        display(outer)
        return outer

    def auto(self):
        """Select and render the first available product (notebook helper)."""
        available = sorted(self.insp.available_products())
        if not available:
            self._set_status("no products available", warn=True)
            return
        if self.product_w.value not in available:
            self.product_w.value = available[0]
            if not self.auto_w.value:
                self._refresh()
        else:
            self._refresh()
