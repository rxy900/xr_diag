"""MetPy Skew-T sounding renderer for derived products."""

import numpy as np

_VERTICAL_DIMS = ("plev", "level", "lev", "vertical", "pressure_level")


def _vertical_dim(da):
    for d in _VERTICAL_DIMS:
        if d in da.dims:
            return d
    raise ValueError(
        f"no vertical dimension found in {list(da.dims)}; "
        f"expected one of {_VERTICAL_DIMS}"
    )


def _to_hpa(p):
    """Normalise a pressure field/coordinate to hPa units."""
    p = p.copy()
    unit = (p.attrs.get("units") or "").strip().lower()
    factor = 1.0
    if unit in ("hpa", ""):
        pass
    elif unit in ("millibar", "millibars", "mb", "mbar"):
        pass
    elif unit == "pa":
        factor = 0.01
    else:
        raise ValueError(f"unknown pressure unit: {p.attrs.get('units')!r}")
    if factor != 1.0:
        p = p * factor
    p.attrs["units"] = "hPa"
    return p


def _nearest_index(coord, value):
    return int(np.abs(np.asarray(coord.values, dtype=float) - value).argmin())


def _pressure_from_coord(ds, dim):
    """Synthesize a 1-D hPa pressure field from a pressure-level coordinate."""
    import xarray as xr

    co = ds.coords.get(dim)
    if co is None or co.size == 0:
        return None
    vals = np.asarray(co.values, dtype=float)
    if not np.isfinite(vals).all():
        return None
    arr = xr.DataArray(vals, dims=(dim,), coords={dim: co})
    arr.attrs["units"] = co.attrs.get("units", "hPa")
    arr = _to_hpa(arr)
    mn, mx = float(vals.min()), float(vals.max())
    hpa = arr.values
    if not (0.5 <= hpa.min() and hpa.max() <= 1150.0 and mn < mx):
        return None
    return arr


def _column(ds, dim, lon=None, lat=None, i=None, j=None, time=None):
    """Return (p, t, q, u, v) 1-D arrays for the selected grid point."""
    t_da = ds.get("t", ds.get("air_temperature"))
    q_da = ds.get("q", ds.get("specific_humidity"))
    p_da = ds.get("p", ds.get("air_pressure"))
    if p_da is None:
        p_da = _pressure_from_coord(ds, dim)
    if t_da is None or q_da is None or p_da is None:
        raise ValueError(
            "dataset must contain t/p/q (air_temperature / "
            "air_pressure / specific_humidity) sounding fields "
            "(or a pressure-level coordinate for p)"
        )
    if dim not in t_da.dims:
        raise ValueError(f"field 't' has no vertical dim '{dim}'")

    indexer = {}
    if "time" in t_da.dims:
        indexer["time"] = 0 if time is None else time
    lon_c = t_da.coords.get("lon", t_da.coords.get("longitude"))
    lat_c = t_da.coords.get("lat", t_da.coords.get("latitude"))
    if i is not None and "lat" in t_da.dims:
        indexer["lat"] = i
    elif lat_c is not None and lat is not None:
        indexer["lat"] = _nearest_index(lat_c, lat)
    if j is not None and "lon" in t_da.dims:
        indexer["lon"] = j
    elif lon_c is not None and lon is not None:
        indexer["lon"] = _nearest_index(lon_c, lon)
    if "lat" in t_da.dims and "lat" not in indexer:
        indexer["lat"] = 0
    if "lon" in t_da.dims and "lon" not in indexer:
        indexer["lon"] = 0

    def grab(name):
        f = ds.get(name)
        return f.isel(indexer) if f is not None else None

    p_idx = {k: v for k, v in indexer.items() if k in p_da.dims}
    p = _to_hpa(p_da.isel(p_idx))
    t = grab(t_da.name)
    q = grab(q_da.name)
    u = grab("u") if grab("u") is not None else grab("eastward_wind")
    v = grab("v") if grab("v") is not None else grab("northward_wind")

    pv = np.asarray(p.values, dtype=float)
    if pv.size > 1 and pv[0] < pv[-1]:
        rev = {t.dims[-1]: slice(None, None, -1)}
        p = p.isel(rev)
        t = t.isel(rev)
        q = q.isel(rev)
        if u is not None:
            u = u.isel(rev)
        if v is not None:
            v = v.isel(rev)
    return p, t, q, u, v


def _quantify(da, default_unit):
    """Attach attrs['units'] (or ``default_unit``) and convert to ``default_unit``."""
    from metpy.units import units as u

    unit = (da.attrs.get("units") or "").strip()
    val = np.asarray(da.values)
    try:
        q = val * u(unit if unit else default_unit)
        return q.to(default_unit)
    except Exception:
        return val * u(default_unit)


def _build_skewt(p, t, q, u=None, v=None, barbs=False, title=None, hodograph=True):
    """Render a Skew-T log-P diagram for one column."""
    from metpy.calc import (
        dewpoint_from_specific_humidity,
        parcel_profile,
        surface_based_cape_cin,
    )
    from metpy.plots import SkewT

    import matplotlib.pyplot as plt

    p_ = _quantify(p, "hPa")
    t_ = _quantify(t, "K")
    q_ = _quantify(q, "dimensionless")

    fig = plt.figure(figsize=(7, 8))
    skew = SkewT(fig, rotation=30, aspect=80.5)

    skew.plot(p_, t_, color="tab:red", linestyle="-", linewidth=2, label="Temperature")
    td = dewpoint_from_specific_humidity(p_, q_)
    skew.plot(p_, td, color="tab:green", linestyle="--", linewidth=2, label="Dewpoint")

    skew.plot_dry_adiabats()
    skew.plot_moist_adiabats()
    skew.plot_mixing_lines()

    try:
        parcel = parcel_profile(p_, t_[0], td[0])
        skew.plot(p_, parcel, color="black", linestyle=":", linewidth=2, label="Parcel")
        cape_ci = surface_based_cape_cin(p_, t_, td)
    except (ValueError, RuntimeError):
        cape_ci = None

    if cape_ci is not None:
        skew.shade_cape(p_, t_, parcel)
        skew.shade_cin(p_, t_, parcel, td)
        cap = float(cape_ci[0].magnitude)
        cin = float(cape_ci[1].magnitude)
        skew.ax.text(
            0.02,
            0.02,
            f"CAPE: {cap:.0f} J/kg\nCIN: {cin:.0f} J/kg",
            transform=skew.ax.transAxes,
            va="bottom",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.6),
        )

    if barbs and u is not None and v is not None:
        skew.plot_barbs(p_, _quantify(u, "m/s"), _quantify(v, "m/s"))

    if hodograph and u is not None and v is not None:
        _add_hodograph_inset(fig, u, v)

    skew.ax.legend(loc="upper left", fontsize=9, framealpha=0.6)
    skew.ax.set_title(title or "")
    return fig


def _add_hodograph_inset(fig, u, v):
    """Hodograph inset (bottom-right) from the column's u/v profile."""
    from metpy.plots import Hodograph

    su, sv = _quantify(u, "m/s"), _quantify(v, "m/s")
    uu, vv = np.asarray(su.magnitude), np.asarray(sv.magnitude)
    good = np.isfinite(uu) & np.isfinite(vv)
    if good.sum() < 2:
        return
    rng = float(max(20.0, np.ceil(np.max(np.hypot(uu[good], vv[good])) / 20.0) * 20.0))
    ax_h = fig.add_axes((0.735, 0.115, 0.2, 0.2))
    h = Hodograph(ax_h, component_range=min(rng, 100.0))
    h.add_grid(increment=20, alpha=0.3)
    h.plot(su[good], sv[good], color="tab:purple", linewidth=1.6)
    ax_h.set_title("Hodograph", fontsize=8, pad=2)
    ax_h.tick_params(labelsize=6)
    for s in ax_h.spines.values():
        s.set_alpha(0.4)


def plot(
    data,
    kind="skewt",
    title=None,
    dataset=None,
    lon=None,
    lat=None,
    i=None,
    j=None,
    time=None,
    barbs=False,
    hodograph=True,
    **kwargs,
):
    """Render a Skew-T sounding at a point."""
    if dataset is None:
        raise ValueError(
            "the 'metpy' backend requires a dataset of the sounding fields; "
            "pass dataset=<xr.Dataset>"
        )
    ds = dataset
    dim = _vertical_dim(ds)
    p, t, q, u, v = _column(ds, dim, lon=lon, lat=lat, i=i, j=j, time=time)
    ttl = title if title is not None else getattr(data, "name", None)
    return _build_skewt(
        p, t, q, u, v, barbs=barbs, title=ttl, hodograph=hodograph
    )
