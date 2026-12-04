"""earthkit-plots renderer for derived products."""

import glob
import os

import numpy as np

from xr_diag.plotting.renderer_mpl import _to_2d, cyclic_lon, dateline_centre

_SCALAR_METHOD = {
    "contourf": "contourf",
    "contour": "contour",
    "pcolormesh": "pcolormesh",
}
_VECTOR_METHOD = {
    "quiver": "quiver",
    "barbs": "barbs",
    "streamplot": "streamplot",
}
_TIMESERIES = {
    "line": "line",
    "bar": "bar",
    "scatter": "scatter",
    "stripes": "stripes",
    "timeseries": "line",
}

_STYLE_BY_NAME = {
    "wind_speed": "wind-speed-10m-m-s",
    "wind_vector": "wind-quiver-m-s",
    "dewpoint": "2m-dewpoint-spectral-celsius",
    "air_temperature": "2m-temperature-spectral-celsius",
}

_VECTOR_STYLES = {"wind-quiver-m-s"}


def _ekp():
    import earthkit.plots as ekp

    return ekp


def _lon_axis(obj):
    """The field's native 1-D longitude axis (DataArray or Dataset), or None when no lon coordinate exists."""
    for name in ("lon", "longitude"):
        if name in obj.coords:
            return np.asarray(obj.coords[name].values, dtype=float)
    return None


def _dateline_crs(lon):
    """A PlateCarree re-centred on the data's central meridian when a regional longitude axis crosses the antimeridian (``dateline_centre`` decides), else None."""
    centre = dateline_centre(lon) if lon is not None else None
    if centre is None:
        return None
    import cartopy.crs as ccrs

    return ccrs.PlateCarree(central_longitude=centre)


def _add_map(fig, domain=None, lon=None):
    """Add a map subplot, resolving a named domain the SUPPORTED way."""
    if domain:
        try:
            return fig.add_map(domain=domain)
        except Exception:
            pass
        return fig.add_map()
    crs = _dateline_crs(lon)
    if crs is not None:
        try:
            return fig.add_map(crs=crs)
        except Exception:
            pass
    return fig.add_map()


def _unit_str(data):
    return data.attrs.get("units")


def _pick_style(data, kind, style):
    if style:
        return style
    name = getattr(data, "name", None)
    if name in _STYLE_BY_NAME:
        return _STYLE_BY_NAME[name]
    return None


def plot(
    data,
    kind="scalar_field",
    title=None,
    style=None,
    domain=None,
    groupby=None,
    row=None,
    column=None,
    reduce=True,
    colored=True,
    cmap="turbo",
    vmin=None,
    vmax=None,
    **kwargs,
):
    """Render a derived DataArray via earthkit-plots."""
    ekp = _ekp()

    keep_dims = {d for d in (groupby, row, column) if d in data.dims}
    if keep_dims:
        reduce = "panel"

    if kind in _TIMESERIES:
        method = _TIMESERIES[kind]
        ts = _time_series(data)
        obj = getattr(ekp.timeseries, method)(
            ts, units=_unit_str(ts), **kwargs
        )
        return _title(obj, title)

    is_vector = kind in _VECTOR_METHOD or (
        isinstance(kind, str) and kind.startswith("vector")
    )
    is_scalar = kind in _SCALAR_METHOD

    recentre = {}
    if not domain:
        crs = _dateline_crs(_lon_axis(data))
        if crs is not None:
            recentre["crs"] = crs

    if is_vector:
        method = _VECTOR_METHOD.get(kind, "quiver")
        u2d = _reduce(data.isel(uv=0), reduce, keep_dims)
        v2d = _reduce(data.isel(uv=1), reduce, keep_dims)
        if (
            colored
            and method in ("quiver", "barbs")
            and not (groupby or row or column)
        ):
            return _vector_colored(
                u2d,
                v2d,
                method=method,
                cmap=cmap,
                domain=domain,
                title=title,
                vmin=vmin,
                vmax=vmax,
                **kwargs,
            )
        ds = _vector_dataset(u2d, v2d)
        obj = ekp.quickplot(
            ds,
            combine_vectors=True,
            method=method,
            units=_unit_str(u2d),
            title=False,
            domain=domain,
            groupby=groupby,
            row=row,
            column=column,
            style=style,
            **recentre,
            **kwargs,
        )
        return _title(obj, title)

    if is_scalar:
        method = _SCALAR_METHOD[kind]
        da = _reduce(data, reduce, keep_dims)
        if (
            vmin is not None
            and vmax is not None
            and not (groupby or row or column)
        ):
            return _scalar_fixed(
                da,
                method=method,
                cmap=cmap,
                domain=domain,
                vmin=vmin,
                vmax=vmax,
                title=title,
            )
        style = _pick_style(da, kind, style)
        obj = ekp.quickplot(
            da,
            units=_unit_str(da),
            method=method,
            title=False,
            domain=domain,
            groupby=groupby,
            row=row,
            column=column,
            style=style,
            **recentre,
            **kwargs,
        )
        return _title(obj, title)

    da = _reduce(data, reduce, keep_dims)
    style = _pick_style(da, kind, style)
    obj = ekp.quickplot(
        da,
        units=_unit_str(da),
        title=False,
        domain=domain,
        groupby=groupby,
        row=row,
        column=column,
        style=style,
        **recentre,
        **kwargs,
    )
    return _title(obj, title)


def _reduce(data, reduce, keep_dims=()):
    """Reduce a field for plotting."""
    if reduce is False or reduce is None:
        return data
    if reduce == "panel":
        drop = [
            d
            for d in data.dims
            if d not in ("lat", "lon") and d not in keep_dims
        ]
        return data.isel({d: 0 for d in drop}) if drop else data
    return _to_2d(data)


def _title(obj, title):
    """Title a rendered object, always on ONE line."""
    if title is None:
        return obj
    for kw in ({"wrap": False, "fontsize": 11}, {"wrap": False}, {}):
        try:
            obj.title(title, **kw)
            return obj
        except TypeError:
            continue
        except Exception:
            return obj
    return obj


def png_bytes(obj):
    """Render an earthkit Map/Figure to PNG bytes at the figure's FIXED canvas size."""
    import io

    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    _open = set(plt.get_fignums())
    fig = getattr(obj, "fig", None)
    if fig is not None:
        fig.savefig(buf, format="png")
    else:
        obj.save(buf)
    _close_figs(_open, getattr(obj, "fig", None))
    return buf.getvalue()


def _close_figs(preserve, extra=None):
    """Close every matplotlib figure that is not in ``preserve``."""
    import matplotlib.pyplot as plt

    targets = []
    if extra is not None:
        targets.append(extra)
    for num in plt.get_fignums():
        if num not in preserve:
            targets.append(plt.figure(num))
    for t in targets:
        try:
            plt.close(t)
        except Exception:
            pass


_SCALAR_FRAME_METHOD = {
    "contourf": "contourf",
    "contour": "contour",
    "pcolormesh": "pcolormesh",
    "scalar_field": "contourf",
}
_VECTOR_FRAME_METHOD = {
    "quiver": "quiver",
    "barbs": "barbs",
    "streamplot": "streamplot",
    "vector_field": "quiver",
}


def animate(
    data,
    kind="contourf",
    dim="time",
    outdir="out",
    basename="frame",
    title=None,
    dpi=120,
    duration=250,
    interactive=False,
    domain=None,
    cmap=None,
    **kwargs,
):
    """Animate a time-varying xarray DataArray via earthkit-plots frames."""
    import os
    import shutil
    import tempfile

    import matplotlib.pyplot as plt
    import xarray as xr

    import earthkit.plots as ekp
    from earthkit.plots.frames import Batch, Browser

    _open = set(plt.get_fignums())

    is_vector = "uv" in data.dims or kind in _VECTOR_FRAME_METHOD

    def _frame_field(da):
        keep = {dim, "lat", "lon", "latitude", "longitude"}
        drop = [d for d in da.dims if d not in keep]
        out = da.isel({d: 0 for d in drop}) if drop else da
        return out.drop_vars("uv", errors="ignore")

    if is_vector:
        if "uv" not in data.dims:
            raise ValueError(
                "vector animation requires a data array stacked along 'uv'"
            )
        method = _VECTOR_FRAME_METHOD.get(kind, "quiver")
        u = _frame_field(data.isel(uv=0)).rename("u")
        v = _frame_field(data.isel(uv=1)).rename("v")
        src = xr.Dataset({"u": u, "v": v})
    else:
        method = _SCALAR_FRAME_METHOD.get(kind, "contourf")
        src = _frame_field(data)

    fig = ekp.Figure(rows=1, columns=1, chainable=True, figsize=(8, 6))
    m = _add_map(fig, domain, _lon_axis(src))
    proxy = Browser(m) if interactive else Batch(m)

    if is_vector:
        getattr(proxy, method)(src, dim=dim, cmap=cmap, **kwargs)
    else:
        getattr(proxy, method)(src, style="auto", dim=dim, cmap=cmap, **kwargs)
    proxy.coastlines()
    proxy.legend()
    if title:
        try:
            proxy.title(title, wrap=False)
        except TypeError:
            proxy.title(title)

    if interactive:
        return {"browser": proxy}

    os.makedirs(outdir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="xr_diag_anim_")
    template = os.path.join(tmp, basename)
    proxy.save(template, dpi=dpi)
    _close_figs(_open)
    pngs = sorted(glob.glob(os.path.join(tmp, f"{basename}_*.png")))
    gif = _make_gif(pngs, outdir, basename, duration)
    shutil.rmtree(tmp, ignore_errors=True)
    return {"gif": gif, "paths": pngs}


def _make_gif(pngs, outdir, basename, duration):
    """Assemble a looped GIF from the per-frame PNG files."""
    from PIL import Image as PILImage

    gif = os.path.join(outdir, f"{basename}.gif")
    if not pngs:
        raise RuntimeError(
            "no frames produced; nothing to assemble into a GIF"
        )
    frames = [PILImage.open(p) for p in pngs]
    frames[0].save(
        gif, save_all=True, append_images=frames[1:], duration=duration, loop=0
    )
    return gif


def _vector_dataset(u, v):
    import xarray as xr

    u = u.drop_vars("uv", errors="ignore").rename("u")
    v = v.drop_vars("uv", errors="ignore").rename("v")
    return xr.Dataset({"u": u, "v": v})


def _vector_colored(
    u,
    v,
    method="quiver",
    cmap="turbo",
    domain=None,
    title=None,
    colorbar_label=None,
    vmin=None,
    vmax=None,
    **kwargs,
):
    """Draw a vector field with arrows coloured by magnitude."""
    import math

    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    import earthkit.plots as ekp

    us = u.squeeze()
    vs = v.squeeze()
    lat = us["lat"].values if "lat" in us.coords else us["latitude"].values
    lon = us["lon"].values if "lon" in us.coords else us["longitude"].values
    lat1 = np.asarray(lat, dtype=float)
    lon1 = np.asarray(lon, dtype=float)
    ua = np.asarray(us.values, dtype=float)
    va = np.asarray(vs.values, dtype=float)
    if ua.ndim != 2 or ua.shape != (lat1.size, lon1.size):
        ua = ua.squeeze()
        va = va.squeeze()
    lon1, (ua, va) = cyclic_lon(lon1, (ua, va))
    lon2d, lat2d = np.meshgrid(lon1, lat1)
    mag = np.sqrt(ua**2 + va**2)

    fig = ekp.Figure(rows=1, columns=1, chainable=True, figsize=(8, 6))
    m = _add_map(fig, domain, lon1)
    m.coastlines()
    m.gridlines()

    if method == "barbs":
        artist_fn = m.current_ax.barbs
    else:
        artist_fn = m.current_ax.quiver
    q = None
    attempts = []
    norm_kwargs = [{"vmin": vmin, "vmax": vmax}]
    if vmin is not None and vmax is not None:
        import matplotlib.colors as mcolors

        norm_kwargs.append(
            {"norm": mcolors.Normalize(float(vmin), float(vmax))}
        )
    norm_kwargs.append({})
    for kw in norm_kwargs:
        try:
            q = artist_fn(
                lon2d,
                lat2d,
                ua,
                va,
                mag,
                cmap=cmap,
                transform=ccrs.PlateCarree(),
                **kw,
            )
            break
        except Exception as exc:
            attempts.append(f"{sorted(kw)}: {exc}")
    if q is None:
        raise RuntimeError("quiver/barbs failed: " + " | ".join(attempts))

    label = colorbar_label or getattr(u, "name", "magnitude")
    cb = fig.fig.colorbar(
        q,
        ax=m.current_ax,
        orientation="horizontal",
        pad=0.10,
        shrink=0.9,
        aspect=28,
        label=label,
    )
    try:
        cb.ax.tick_params(labelsize="small")
    except Exception:
        pass

    _title(fig, title)
    return fig


def _scalar_fixed(
    data,
    method="contourf",
    cmap="turbo",
    domain=None,
    vmin=None,
    vmax=None,
    title=None,
    colorbar_label=None,
):
    """Scalar map with a PINNED value range, drawn directly on an earthkit Map (fixed ``linspace`` levels + own colorbar)."""
    import cartopy.crs as ccrs

    import earthkit.plots as ekp

    da = data.squeeze()
    lat = da["lat"].values if "lat" in da.coords else da["latitude"].values
    lon = da["lon"].values if "lon" in da.coords else da["longitude"].values
    lat1 = np.asarray(lat, dtype=float)
    lon1 = np.asarray(lon, dtype=float)
    vals = np.asarray(da.values, dtype=float)
    if vals.shape != (lat1.size, lon1.size):
        vals = vals.reshape((lat1.size, lon1.size))
    lon1, (vals,) = cyclic_lon(lon1, (vals,))
    lon2d, lat2d = np.meshgrid(lon1, lat1)

    fig = ekp.Figure(rows=1, columns=1, chainable=True, figsize=(8, 6))
    m = _add_map(fig, domain, lon1)
    m.coastlines()
    m.gridlines()

    vmin, vmax = float(vmin), float(vmax)
    levels = np.linspace(vmin, vmax, 21)
    ax = m.current_ax
    if method == "contour":
        cs = ax.contour(
            lon2d,
            lat2d,
            vals,
            levels=levels,
            cmap=cmap,
            transform=ccrs.PlateCarree(),
        )
    elif method == "pcolormesh":
        cs = ax.pcolormesh(
            lon2d,
            lat2d,
            vals,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            transform=ccrs.PlateCarree(),
        )
    else:
        cs = ax.contourf(
            lon2d,
            lat2d,
            vals,
            levels=levels,
            cmap=cmap,
            extend="both",
            transform=ccrs.PlateCarree(),
        )

    label = colorbar_label or getattr(data, "name", None) or "field"
    cb = fig.fig.colorbar(
        cs,
        ax=ax,
        orientation="horizontal",
        pad=0.10,
        shrink=0.9,
        aspect=28,
        label=label,
    )
    try:
        cb.ax.tick_params(labelsize="small")
    except Exception:
        pass

    _title(fig, title)
    return fig


def _time_series(data):
    """Reduce a field to a 1D time series by spatial averaging over non-time dims."""
    import xarray as xr

    da = data
    if "uv" in da.dims:
        da = da.isel(uv=0)
    if "time" not in da.dims:
        raise ValueError("timeseries plots require a 'time' dimension")
    reduce_dims = [d for d in da.dims if d != "time"]
    ts = da.mean(reduce_dims) if reduce_dims else da
    return ts.reset_coords(drop=True)


_REUSABLE_KINDS = ("contourf", "contour", "pcolormesh", "quiver", "barbs")


def _frame_grid(step, is_vector):
    """Extract the plotting grid from one time step."""
    da = step.squeeze()
    if is_vector:
        u = da.isel(uv=0)
        v = da.isel(uv=1)
        lat = u["lat"].values if "lat" in u.coords else u["latitude"].values
        lon = u["lon"].values if "lon" in u.coords else u["longitude"].values
        lat1 = np.asarray(lat, dtype=float)
        lon1 = np.asarray(lon, dtype=float)
        ua = np.asarray(u.values, dtype=float)
        va = np.asarray(v.values, dtype=float)
        if ua.ndim != 2 or ua.shape != (lat1.size, lon1.size):
            ua = ua.squeeze()
            va = va.squeeze()
        lon1, (ua, va) = cyclic_lon(lon1, (ua, va))
        lon2d, lat2d = np.meshgrid(lon1, lat1)
        return lon2d, lat2d, ua, va, np.sqrt(ua**2 + va**2)
    lat = da["lat"].values if "lat" in da.coords else da["latitude"].values
    lon = da["lon"].values if "lon" in da.coords else da["longitude"].values
    lat1 = np.asarray(lat, dtype=float)
    lon1 = np.asarray(lon, dtype=float)
    vals = np.asarray(da.values, dtype=float)
    if vals.shape != (lat1.size, lon1.size):
        vals = vals.reshape((lat1.size, lon1.size))
    lon1, (vals,) = cyclic_lon(lon1, (vals,))
    lon2d, lat2d = np.meshgrid(lon1, lat1)
    return lon2d, lat2d, vals


class FrameRenderer:
    """Figure-reuse frame renderer: build the map ONCE per frame signature (kind / cmap / domain / pinned range / grid), then re-render each frame by updating only the data artist."""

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
        if kind not in _REUSABLE_KINDS:
            raise ValueError(f"kind {kind!r} is not reusable")
        import earthkit.plots as ekp

        self.kind = kind
        self.is_vector = kind in ("quiver", "barbs")
        self._cmap = cmap
        self._vmin = vmin
        self._vmax = vmax
        self._scale = scale
        self._closed = False

        grid = _frame_grid(sample, self.is_vector)
        if self.is_vector:
            self._lon2d, self._lat2d, _, _, _ = grid
        else:
            self._lon2d, self._lat2d, _ = grid

        self._fig = ekp.Figure(
            rows=1, columns=1, chainable=True, figsize=(8, 6)
        )
        self._m = _add_map(self._fig, domain, _lon_axis(sample))
        self._m.coastlines()
        self._m.gridlines()
        self._ax = self._m.current_ax
        self._artist = self._build_artist(grid, cmap, vmin, vmax, scale)
        label = getattr(sample, "name", None) or "field"
        cb = self._fig.fig.colorbar(
            self._artist,
            ax=self._ax,
            orientation="horizontal",
            pad=0.10,
            shrink=0.9,
            aspect=28,
            label=label,
        )
        try:
            cb.ax.tick_params(labelsize="small")
        except Exception:
            pass
        _title(self._fig, title)

    def _build_artist(self, grid, cmap, vmin, vmax, scale):
        """Create the data artist once; returns the artist (its per-frame update lives in ``render``)."""
        import matplotlib.colors as mcolors

        import cartopy.crs as ccrs

        ax = self._ax
        if self.is_vector:
            lon2d, lat2d, _, _, _ = grid
            if self.kind == "quiver":
                kw = {"norm": mcolors.Normalize(float(vmin), float(vmax))}
                if scale is not None:
                    kw["scale"] = scale
                return ax.quiver(
                    lon2d,
                    lat2d,
                    grid[2],
                    grid[3],
                    grid[4],
                    cmap=cmap,
                    transform=ccrs.PlateCarree(),
                    **kw,
                )
            return ax.barbs(
                lon2d,
                lat2d,
                grid[2],
                grid[3],
                grid[4],
                cmap=cmap,
                norm=mcolors.Normalize(float(vmin), float(vmax)),
                transform=ccrs.PlateCarree(),
            )
        lon2d, lat2d, vals = grid
        if self.kind == "pcolormesh":
            return ax.pcolormesh(
                lon2d,
                lat2d,
                vals,
                cmap=cmap,
                vmin=float(vmin),
                vmax=float(vmax),
                transform=ccrs.PlateCarree(),
            )
        levels = np.linspace(float(vmin), float(vmax), 21)
        if self.kind == "contour":
            return ax.contour(
                lon2d,
                lat2d,
                vals,
                levels=levels,
                cmap=cmap,
                transform=ccrs.PlateCarree(),
            )
        return ax.contourf(
            lon2d,
            lat2d,
            vals,
            levels=levels,
            cmap=cmap,
            extend="both",
            transform=ccrs.PlateCarree(),
        )

    @property
    def quiver_scale(self):
        """The creation-time arrow scale (None for non-quiver kinds)."""
        return (
            getattr(self._artist, "scale", None)
            if self.kind == "quiver"
            else None
        )

    def render(self, step, title=None):
        """Update the artist with ``step``'s data and return PNG bytes."""
        import io

        if self._closed:
            raise RuntimeError("FrameRenderer is closed")
        grid = _frame_grid(step, self.is_vector)
        if self.kind == "pcolormesh":
            self._artist.set_array(grid[2])
        elif self.kind == "quiver":
            self._artist.set_UVC(grid[2], grid[3], grid[4])
        else:
            self._artist.remove()
            self._artist = self._build_artist(
                grid, self._cmap, self._vmin, self._vmax, self._scale
            )
        _title(self._fig, title)
        buf = io.BytesIO()
        self._fig.fig.savefig(buf, format="png")
        return buf.getvalue()

    def close(self):
        if self._closed:
            return
        self._closed = True
        import matplotlib.pyplot as plt

        try:
            plt.close(self._fig.fig)
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


_PARALLEL_FRAME_CACHE = {"sig": None}


def render_frame_parallel(step, title, kind, cmap, domain, vmin, vmax, scale):
    """dask-distributed worker entry point: render ONE frame to PNG bytes."""
    try:
        key = (
            kind,
            str(cmap),
            domain,
            None if vmin is None else float(vmin),
            None if vmax is None else float(vmax),
            None if scale is None else float(scale),
            tuple(step.shape),
            str(step.dtype),
        )
        hit = _PARALLEL_FRAME_CACHE["sig"]
        if hit is None or hit[0] != key:
            if hit is not None:
                hit[1].close()
            fr = FrameRenderer(
                step,
                kind=kind,
                cmap=cmap,
                domain=domain,
                vmin=vmin,
                vmax=vmax,
                scale=scale,
                title=title,
            )
            _PARALLEL_FRAME_CACHE["sig"] = (key, fr)
        else:
            fr = hit[1]
        return fr.render(step, title=title), ""
    except Exception as exc:
        return b"", f"parallel frame failed: {type(exc).__name__}: {exc}"
