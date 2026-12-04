"""Matplotlib + cartopy renderer for derived products."""

import matplotlib.pyplot as plt
import numpy as np

_REDUCE_DIMS = ("time", "plev", "lev", "level", "vertical", "pressure_level")


def _to_2d(data, reduce_dims=_REDUCE_DIMS):
    """Reduce a DataArray to a single 2D (lat, lon) slice for plotting."""
    da = data
    for d in reduce_dims:
        if d in da.dims:
            da = da.isel({d: 0})
    da = da.squeeze()
    return da


def _coords(data):
    lon = None
    for name in ("lon", "longitude"):
        if name in data.coords:
            lon = data.coords[name]
            break
    lat = None
    for name in ("lat", "latitude"):
        if name in data.coords:
            lat = data.coords[name]
            break
    return lon, lat


def cyclic_lon(lon, fields=()):
    """Close the cyclic seam of a near-global longitude axis."""
    lon = np.asarray(lon, dtype=float)
    out = [np.asarray(f) for f in fields]
    if lon.ndim != 1 or lon.size < 3:
        return lon, out
    d = np.diff(lon)
    if not (np.all(d > 0) or np.all(d < 0)):
        return lon, out
    if abs(float(lon[-1] - lon[0])) < 300.0:
        return lon, out
    seam = float(lon[0]) + (360.0 if d[0] > 0 else -360.0)
    out = [np.concatenate([f, f[:, :1]], axis=1) for f in out]
    return np.append(lon, seam), out


def dateline_centre(lon):
    """Central meridian for re-centring a map whose REGIONAL longitude axis crosses the antimeridian, else None."""
    lon = np.asarray(lon, dtype=float)
    if lon.ndim != 1 or lon.size < 2:
        return None
    d = np.diff(lon)
    if not (np.all(d > 0) or np.all(d < 0)):
        return None
    lo, hi = float(lon.min()), float(lon.max())
    if hi - lo >= 300.0:
        return None
    if not (lo < 180.0 < hi):
        return None
    return 0.5 * (lo + hi)


def _new_axes(data):
    """Build the figure/axes for a field."""
    lon, lat = _coords(data)
    if lon is not None and lat is not None:
        import cartopy.crs as ccrs

        centre = dateline_centre(np.asarray(lon.values, dtype=float))
        if centre is not None:
            projection = ccrs.PlateCarree(central_longitude=centre)
        else:
            projection = ccrs.PlateCarree()
        fig = plt.figure()
        ax = plt.axes(projection=projection)
        return fig, ax, True, ccrs.PlateCarree()
    fig, ax = plt.subplots()
    return fig, ax, False, None


def _finish(ax, projected, lon, lat, title, cbar=None):
    if projected:
        import cartopy.feature as cfeature

        ax.coastlines()
        ax.gridlines(linewidth=0.3, color="gray", alpha=0.5)
        if cbar is not None:
            cbar.label = "units"
    ax.set_title(title)
    return ax


def plot_scalar(data, kind="contourf", title=None, vmin=None, vmax=None):
    """Scalar map; ``vmin``/``vmax`` pin the colour scale when given."""
    data = _to_2d(data)
    lon, lat = _coords(data)
    fig, ax, projected, transform = _new_axes(data)
    vals = np.asarray(data.values)
    x = np.asarray(lon.values) if lon is not None else np.arange(vals.shape[1])
    y = np.asarray(lat.values) if lat is not None else np.arange(vals.shape[0])
    if lon is not None:
        x, (vals,) = cyclic_lon(x, (vals,))
    kw = {"transform": transform} if transform is not None else {}
    if kind == "contour":
        cs = ax.contour(x, y, vals, cmap="viridis", vmin=vmin, vmax=vmax, **kw)
    elif kind == "pcolormesh":
        cs = ax.pcolormesh(
            x,
            y,
            vals,
            shading="auto",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            **kw,
        )
    else:
        cs = ax.contourf(
            x, y, vals, cmap="viridis", vmin=vmin, vmax=vmax, **kw
        )
    cbar = fig.colorbar(
        cs, ax=ax, orientation="horizontal", pad=0.10, shrink=0.9, aspect=28
    )
    _finish(
        ax, projected, lon, lat, title or getattr(data, "name", "field"), cbar
    )
    return fig


def plot_vector(data, kind="quiver", title=None, step=4, vmin=None, vmax=None):
    """Vector map (no magnitude colouring on this renderer, so ``vmin``/ ``vmax`` are accepted for signature compatibility and ignored)."""
    u = _to_2d(data.isel(uv=0))
    v = _to_2d(data.isel(uv=1))
    lon, lat = _coords(data)
    fig, ax, projected, transform = _new_axes(data)
    U = np.asarray(u.values)
    V = np.asarray(v.values)
    if lon is not None and lat is not None:
        lon1, (U, V) = cyclic_lon(np.asarray(lon.values, dtype=float), (U, V))
        Xg, Yg = np.meshgrid(lon1, np.asarray(lat.values))
    else:
        Yg, Xg = np.mgrid[0 : U.shape[0], 0 : U.shape[1]]
    kw = {"transform": transform} if transform is not None else {}
    sl = slice(None, None, step)
    q = ax.quiver(
        Xg[sl, sl],
        Yg[sl, sl],
        U[sl, sl],
        V[sl, sl],
        angles="xy",
        scale_units="xy",
        scale=1.0,
        **kw,
    )
    _finish(ax, projected, lon, lat, title or getattr(data, "name", "vector"))
    return fig


def plot(data, kind="scalar_field", title=None, **kwargs):
    if kind in ("vector_field", "quiver", "barbs", "streamplot"):
        return plot_vector(data, kind=kind, title=title, **kwargs)
    return plot_scalar(data, kind=kind, title=title, **kwargs)
