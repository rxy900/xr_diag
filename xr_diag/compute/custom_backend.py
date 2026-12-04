"""Custom backends (not covered by MetPy): vector pairing and pressure integrals."""

import numpy as np

import xarray as xr

from xr_diag.compute.metpy_backend import _ensure_units


def wind_vector(eastward_wind, northward_wind):
    """Return a DataArray stacked along a new 'uv' dim with components u, v."""
    u = eastward_wind.rename("u").assign_coords(uv="u")
    v = northward_wind.rename("v").assign_coords(uv="v")
    out = xr.concat([u, v], dim="uv").rename("wind_vector")
    out.attrs["units"] = "m s-1"
    out.attrs["description"] = "vector with components u, v along dim 'uv'"
    return out


def moisture_flux(specific_humidity, eastward_wind, northward_wind):
    """Horizontal moisture flux vector q * (u, v) along a new 'uv' dim."""
    q = _ensure_units(specific_humidity, "specific_humidity")
    u = _ensure_units(eastward_wind, "eastward_wind")
    v = _ensure_units(northward_wind, "northward_wind")
    fu = (q * u).rename("u").assign_coords(uv="u")
    fv = (q * v).rename("v").assign_coords(uv="v")
    out = xr.concat([fu, fv], dim="uv").rename("moisture_flux")
    out.attrs["units"] = "kg kg-1 m s-1"
    out.attrs["description"] = "moisture flux vector q*(u,v) along dim 'uv'"
    return out


def integrated_vapor_transport(
    specific_humidity, eastward_wind, northward_wind, air_pressure, dim="plev"
):
    """IVT = (1/g) * integral of q*V dp from the top of the column to the bottom (physically positive transport direction), per pressure layer."""
    q = _ensure_units(specific_humidity, "specific_humidity")
    u = _ensure_units(eastward_wind, "eastward_wind")
    v = _ensure_units(northward_wind, "northward_wind")

    iu = _vertical_pressure_integral(q * u, air_pressure, dim)
    iv = _vertical_pressure_integral(q * v, air_pressure, dim)

    uu = iu.rename("u").assign_coords(uv="u")
    vv = iv.rename("v").assign_coords(uv="v")
    out = xr.concat([uu, vv], dim="uv").rename("ivt")
    out.attrs["units"] = "kg m-1 s-1"
    out.attrs["description"] = "integrated vapor transport vector (uv dim)"
    return out


def _layer_average(field, dp, dim):
    """Midpoint (trapezoid) layer values of ``field`` integrated against ``dp``."""
    lower = field.isel({dim: slice(0, -1)}).drop_vars(dim, errors="ignore")
    upper = field.isel({dim: slice(1, None)}).drop_vars(dim, errors="ignore")
    dp = dp.drop_vars(dim, errors="ignore")
    layers = 0.5 * (lower + upper)
    return (layers * dp).sum(dim)


def _pressure_in_pascals(air_pressure):
    """Return air_pressure in Pa (handles hPa / Pa / kPa / missing units)."""
    p = _ensure_units(air_pressure, "air_pressure")
    u = str(p.attrs.get("units", "")).lower()
    if "kpa" in u:
        return p * 1000.0
    if "hpa" in u or "mb" in u or "millibar" in u:
        return p * 100.0
    if "pa" in u or "pascal" in u or "n m-2" in u:
        return p
    return p * 100.0


def _integral_sign(air_pressure, dim):
    """+1 when integrating along the axis equals top->bottom, else -1."""
    co = air_pressure.coords.get(dim)
    if co is not None and co.size > 1:
        first, last = float(co.values[0]), float(co.values[-1])
    else:
        first = float(np.nanmean(air_pressure.isel({dim: 0}).values))
        last = float(np.nanmean(air_pressure.isel({dim: -1}).values))
    return 1.0 if first < last else -1.0


def _vertical_pressure_integral(field, air_pressure, dim, g=9.80665):
    """(1/g) * integral of field dp from the top of the column to the bottom."""
    p = _pressure_in_pascals(air_pressure)
    dp = p.diff(dim)
    sign = _integral_sign(p, dim)
    return sign * _layer_average(field, dp, dim) / g


def moisture_flux_magnitude(specific_humidity, eastward_wind, northward_wind):
    """|Fq| = q * sqrt(u^2 + v^2)."""
    q = _ensure_units(specific_humidity, "specific_humidity")
    u = _ensure_units(eastward_wind, "eastward_wind")
    v = _ensure_units(northward_wind, "northward_wind")
    mag = (q * np.sqrt(u**2 + v**2)).rename("moisture_flux_magnitude")
    mag.attrs["units"] = "kg kg-1 m s-1"
    return mag


def moisture_flux_divergence(specific_humidity, eastward_wind, northward_wind):
    """div(qV) = d(qu)/dx + d(qv)/dy (spherical form, pole-safe)."""
    from xr_diag.compute.metpy_backend import spherical_divergence

    q = _ensure_units(specific_humidity, "specific_humidity")
    u = _ensure_units(eastward_wind, "eastward_wind")
    v = _ensure_units(northward_wind, "northward_wind")
    out = spherical_divergence(q * u, q * v)
    out = out.rename("moisture_flux_divergence")
    out.attrs["units"] = "kg kg-1 s-1"
    return out


def integrated_vapor_transport_magnitude(
    specific_humidity, eastward_wind, northward_wind, air_pressure, dim="plev"
):
    """|IVT| = sqrt(IVTu^2 + IVTv^2), integrated from q and (u, v)."""
    import numpy as np

    q = _ensure_units(specific_humidity, "specific_humidity")
    u = _ensure_units(eastward_wind, "eastward_wind")
    v = _ensure_units(northward_wind, "northward_wind")
    iu = _vertical_pressure_integral(q * u, air_pressure, dim)
    iv = _vertical_pressure_integral(q * v, air_pressure, dim)
    mag = np.sqrt(iu**2 + iv**2).rename("integrated_vapor_transport_magnitude")
    mag.attrs["units"] = "kg m-1 s-1"
    return mag


def precipitable_water(specific_humidity, air_pressure, dim="plev"):
    """Precipitable water PW = (1/g) integral(q dp), over pressure layers."""
    q = _ensure_units(specific_humidity, "specific_humidity")
    pw = _vertical_pressure_integral(q, air_pressure, dim)
    pw = pw.rename("precipitable_water")
    pw.attrs["units"] = "kg m-2"
    return pw


def daily_temperature_range(air_temperature_max, air_temperature_min):
    """DTR = Tmax - Tmin."""
    tmax = _ensure_units(air_temperature_max, "air_temperature")
    tmin = _ensure_units(air_temperature_min, "air_temperature")
    out = (tmax - tmin).rename("daily_temperature_range")
    out.attrs["units"] = tmax.attrs.get("units", "K")
    return out


def lapse_rate(air_temperature, geopotential, dim="plev"):
    """Environmental lapse rate Gamma = -dT/dz (K km-1)."""
    t = _ensure_units(air_temperature, "air_temperature")
    phi = _ensure_units(geopotential, "geopotential")
    if dim not in t.dims:
        raise ValueError(f"lapse_rate needs a '{dim}' dimension")
    z = phi / 9.80665
    dz = z.diff(dim)
    dz = dz.assign_coords({dim: dz[dim]})
    dt = t.diff(dim)
    gamma = -(dt / dz) * 1000.0
    out = gamma.rename("lapse_rate")
    out.attrs["units"] = "K km-1"
    return out


def ocean_current_vector(
    eastward_sea_water_velocity, northward_sea_water_velocity
):
    """Ocean current vector (uo, vo) stacked along a new 'uv' dim."""
    u = eastward_sea_water_velocity.rename("u").assign_coords(uv="u")
    v = northward_sea_water_velocity.rename("v").assign_coords(uv="v")
    out = xr.concat([u, v], dim="uv").rename("ocean_current_vector")
    out.attrs["units"] = "m s-1"
    return out


def vector_magnitude(vector_x, vector_y):
    """|V| = sqrt(Vx^2 + Vy^2) for a generic two-component vector."""
    return np.sqrt(vector_x**2 + vector_y**2).rename("vector_magnitude")


def vector_direction(vector_x, vector_y):
    """Compass direction (deg, from-north, clockwise) the vector comes FROM (MetPy's ``wind_direction`` default 'from' convention)."""
    import metpy.calc as mpcalc

    u = _ensure_units(vector_x, "vector_x")
    v = _ensure_units(vector_y, "vector_y")
    return (
        mpcalc.wind_direction(u, v)
        .rename("vector_direction")
        .metpy.dequantify()
    )


def _to_mm(field):
    """Convert a precipitation field to mm (1 mm == 1 kg m-2)."""
    u = str(field.attrs.get("units", "")).lower()
    if "kg" in u or u in ("mm", "millimeter", "millimetre"):
        return field.copy()
    if u in ("m", "meter", "metre", "meters", "metres"):
        return field * 1000.0
    return field.copy()


def _time_step_seconds(field, dim):
    """Seconds between successive coords along ``dim`` for a numeric/dt64 coord."""
    import numpy as np

    import pandas as pd

    vals = field[dim].values
    if np.issubdtype(vals.dtype, np.datetime64):
        t = (
            pd.to_datetime(vals)
            .values.astype("datetime64[s]")
            .astype(np.int64)
        )
    else:
        t = np.asarray(vals, dtype=float)
    return np.diff(t)


def precipitation_rate(precipitation, dim="time"):
    """Convert accumulated precipitation (per step) to a rate."""
    import numpy as np

    import xarray as xr

    if dim not in precipitation.dims:
        raise ValueError(f"precipitation_rate needs a '{dim}' dimension")
    mm = _to_mm(precipitation)
    dt_s = _time_step_seconds(mm, dim)
    if np.any(dt_s <= 0):
        raise ValueError(
            "time coordinate must be strictly increasing for precipitation_rate"
        )
    dt_da = xr.DataArray(
        np.asarray(dt_s, dtype=float),
        dims=(dim,),
        coords={dim: mm[dim].values[1:]},
    )
    rate = (mm.diff(dim) / dt_da).rename("precipitation_rate")
    rate.attrs["units"] = "kg m-2 s-1"
    return rate


def precipitation_accumulation(precipitation, dim="time"):
    """Total precipitation accumulated over the time window."""
    if dim not in precipitation.dims:
        raise ValueError(
            f"precipitation_accumulation needs a '{dim}' dimension"
        )
    out = _to_mm(precipitation).sum(dim).rename("precipitation_accumulation")
    out.attrs["units"] = "mm"
    return out


def wind_shear(eastward_wind, northward_wind, geopotential, dim="plev"):
    """Vertical wind shear S = sqrt((du/dz)^2 + (dv/dz)^2), in m s-1 km-1."""
    u = _ensure_units(eastward_wind, "eastward_wind")
    v = _ensure_units(northward_wind, "northward_wind")
    phi = _ensure_units(geopotential, "geopotential")
    if dim not in u.dims:
        raise ValueError(f"wind_shear needs a '{dim}' dimension")
    z = phi / 9.80665
    dz = z.diff(dim)
    dz = dz.assign_coords({dim: dz[dim]})
    du = u.diff(dim)
    dv = v.diff(dim)
    shear_s = np.sqrt((du / dz) ** 2 + (dv / dz) ** 2)
    out = (shear_s * 1000.0).rename("wind_shear")
    out.attrs = {"units": "m s-1 km-1"}
    return out


def geostrophic_wind(geopotential, latitude=None, longitude=None):
    """Geostrophic wind (ug, vg) from a geopotential field."""
    from xr_diag.compute.metpy_backend import (
        _lat_coord,
        coriolis_parameter,
        spherical_gradient,
    )

    phi = _ensure_units(geopotential, "geopotential")
    if phi.name is None:
        phi = phi.rename("geopotential")
    lat = latitude if latitude is not None else _lat_coord(phi)
    f = coriolis_parameter(lat)
    dphidx, dphidy = spherical_gradient(phi)
    ug = -(dphidy / f)
    vg = dphidx / f
    uu = ug.rename("u").assign_coords(uv="u")
    vv = vg.rename("v").assign_coords(uv="v")
    out = xr.concat([uu, vv], dim="uv").rename("geostrophic_wind")
    out.attrs["units"] = "m s-1"
    out.attrs["description"] = "geostrophic wind (ug, vg) along dim 'uv'"
    return out


def integrated_vapor_transport_u(
    specific_humidity, eastward_wind, air_pressure, dim="plev"
):
    """IVTu = (1/g) integral(q u dp) over pressure levels."""
    q = _ensure_units(specific_humidity, "specific_humidity")
    u = _ensure_units(eastward_wind, "eastward_wind")
    iu = _vertical_pressure_integral(q * u, air_pressure, dim)
    out = iu.rename("eastward_integrated_vapor_transport")
    out.attrs = {"units": "kg m-1 s-1"}
    return out


def integrated_vapor_transport_v(
    specific_humidity, northward_wind, air_pressure, dim="plev"
):
    """IVTv = (1/g) integral(q v dp) over pressure levels."""
    q = _ensure_units(specific_humidity, "specific_humidity")
    v = _ensure_units(northward_wind, "northward_wind")
    iv = _vertical_pressure_integral(q * v, air_pressure, dim)
    out = iv.rename("northward_integrated_vapor_transport")
    out.attrs = {"units": "kg m-1 s-1"}
    return out


def layer_thickness(geopotential, dim="plev"):
    """Thickness (m) of each adjacent layer: Z_upper - Z_lower."""
    if dim not in geopotential.dims:
        raise ValueError(f"layer_thickness needs a '{dim}' dimension")
    phi = _ensure_units(geopotential, "geopotential")
    z = phi / 9.80665
    out = np.abs(z.diff(dim)).rename("layer_thickness")
    out.attrs = {"units": "m"}
    return out


def pressure_thickness(air_pressure, dim="plev"):
    """Delta_p = p_lower - p_upper (Pa) for each adjacent pressure layer."""
    p = _pressure_in_pascals(air_pressure)
    if dim not in p.dims:
        raise ValueError(f"pressure_thickness needs a '{dim}' dimension")
    out = np.abs(p.diff(dim)).rename("pressure_thickness")
    out.attrs = {"units": "Pa"}
    return out


def _find_freezing_height(z, t, target, dim):
    """Linearly interpolate the height at which a profile crosses ``target``."""
    lead = [d for d in t.dims if d != dim]
    coords = {d: t.coords[d] for d in lead}
    zt = z.transpose(*lead, dim).values.reshape((-1, z.sizes[dim]))
    tt = t.transpose(*lead, dim).values.reshape((-1, t.sizes[dim]))
    n_pts = zt.shape[0]
    out = np.full(n_pts, np.nan)
    for i in range(n_pts):
        tz, tv = zt[i], tt[i]
        for k in range(tv.size - 1):
            (a, b) = (tv[k], tv[k + 1])
            if (a - target) * (b - target) <= 0.0 and a != b:
                frac = (target - a) / (b - a)
                out[i] = tz[k] + frac * (tz[k + 1] - tz[k])
                break
    shape = [t.sizes[d] for d in lead]
    return xr.DataArray(out.reshape(shape), dims=lead, coords=coords)


FREEZING_LEVEL_CEILING_HPA = 100.0


def _coord_pressure_hpa(t, dim):
    """Level-coordinate pressures in hPa, or None when unresolvable."""
    co = t.coords.get(dim)
    if co is None:
        return None
    u = str(co.attrs.get("units", "")).lower()
    if u and not any(s in u for s in ("pa", "mb", "millibar", "pascal")):
        return None
    try:
        vals = np.asarray(co.values, dtype=float)
    except (TypeError, ValueError):
        return None
    if vals.size == 0 or not np.isfinite(vals).any():
        return None
    if "kpa" in u:
        return vals * 10.0
    if "hpa" in u or "mb" in u or "millibar" in u:
        return vals
    if "pa" in u or "pascal" in u:
        return vals / 100.0
    return vals / 100.0 if float(np.nanmedian(np.abs(vals))) > 2000.0 else vals


def freezing_level(
    air_temperature,
    geopotential,
    dim="plev",
    ceiling_hpa=FREEZING_LEVEL_CEILING_HPA,
):
    """Height (m) of the 0 degC isotherm, interpolated where T(z) = 273.15 K."""
    t = _ensure_units(air_temperature, "air_temperature")
    phi = _ensure_units(geopotential, "geopotential")
    if dim not in t.dims:
        raise ValueError(f"freezing_level needs a '{dim}' dimension")
    z = phi / 9.80665
    if ceiling_hpa is not None:
        p_hpa = _coord_pressure_hpa(t, dim)
        if p_hpa is not None:
            above = xr.DataArray(
                p_hpa < float(ceiling_hpa), dims=(dim,), coords={dim: t[dim]}
            )
            t = t.where(~above)
    out = _find_freezing_height(z, t, 273.15, dim).rename(
        "freezing_level_height"
    )
    out.attrs["units"] = "m"
    return out


_PRECIP_GROUPS = {
    "month": "time.month",
    "monthly": "time.month",
    "dayofyear": "time.dayofyear",
    "day": "time.dayofyear",
    "season": "time.season",
    "year": "time.year",
}


def _precip_climatology(precipitation, freq, dim):
    p = _to_mm(precipitation)
    if dim not in p.dims:
        raise ValueError(f"precipitation anomaly needs a '{dim}' dimension")
    key = _PRECIP_GROUPS.get(str(freq), freq)
    g = p.groupby(key)
    return g, g.mean(dim)


def precipitation_anomaly(precipitation, freq="month", dim="time"):
    """P_anom = P - P_climatology (mm); climatology = same-period mean over the record."""
    g, clim = _precip_climatology(precipitation, freq, dim)
    out = (g - clim).rename("precipitation_anomaly")
    out.attrs = {"units": "mm"}
    return out


def precipitation_percent_anomaly(precipitation, freq="month", dim="time"):
    """P_percent = 100 (P - P_climatology)/P_climatology (%)."""
    g, clim = _precip_climatology(precipitation, freq, dim)
    out = (100.0 * (g / clim) - 100.0).rename("precipitation_percent_anomaly")
    out.attrs = {"units": "percent"}
    return out
