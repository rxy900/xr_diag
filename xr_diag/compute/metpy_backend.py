"""Backends built on MetPy."""

import os
import warnings

import numpy as np
import xarray as xr

import metpy.calc as mpcalc

from xr_diag.compute.parcel_kernels import _parcel_kernel

_FALLBACK_UNITS = {
    "eastward_wind": "m s-1",
    "northward_wind": "m s-1",
    "air_temperature": "K",
    "specific_humidity": "1",
    "air_pressure": "hPa",
}


def _ordered(out, ref):
    """Transpose ``out`` onto ``ref``'s dim order when the dim sets match."""
    if (
        isinstance(out, xr.DataArray)
        and isinstance(ref, xr.DataArray)
        and set(out.dims) == set(ref.dims)
        and out.dims != ref.dims
    ):
        out = out.transpose(*ref.dims)
    return out


def _ensure_units(arr, role):
    arr = arr.copy()
    if not arr.attrs.get("units"):
        arr.attrs["units"] = _FALLBACK_UNITS.get(role, "")
    return arr


def wind_speed(eastward_wind, northward_wind):
    u = _ensure_units(eastward_wind, "eastward_wind")
    v = _ensure_units(northward_wind, "northward_wind")
    return mpcalc.wind_speed(u, v).rename("wind_speed").metpy.dequantify()


def wind_direction(eastward_wind, northward_wind):
    """Compass direction (degrees, from-north, clockwise) the wind blows FROM (meteorological convention; MetPy's default ``convention='from'``)."""
    u = _ensure_units(eastward_wind, "eastward_wind")
    v = _ensure_units(northward_wind, "northward_wind")
    return (
        mpcalc.wind_direction(u, v).rename("wind_direction").metpy.dequantify()
    )


def relative_humidity(specific_humidity, air_temperature, air_pressure):
    """RH = 100 e/es(T) in percent; e from q, p via MetPy."""
    q = _ensure_units(specific_humidity, "specific_humidity")
    t = _ensure_units(air_temperature, "air_temperature")
    p = _ensure_units(air_pressure, "air_pressure")
    out = mpcalc.relative_humidity_from_specific_humidity(
        pressure=p, temperature=t, specific_humidity=q
    )
    out = (
        (100.0 * _ordered(out, t))
        .rename("relative_humidity")
        .metpy.dequantify()
    )
    out.attrs["units"] = "percent"
    return out


def dewpoint(specific_humidity, air_temperature, air_pressure):
    """Dewpoint Td (degC) from p and q via MetPy."""
    q = _ensure_units(specific_humidity, "specific_humidity")
    p = _ensure_units(air_pressure, "air_pressure")
    out = mpcalc.dewpoint_from_specific_humidity(p, q)
    return _ordered(out, q).rename("dewpoint").metpy.dequantify()


def mixing_ratio(specific_humidity):
    """Mixing ratio r = q/(1-q) via MetPy's specific-humidity converter."""
    q = _ensure_units(specific_humidity, "specific_humidity")
    out = mpcalc.mixing_ratio_from_specific_humidity(q)
    return out.rename("mixing_ratio").metpy.dequantify()


def potential_temperature(air_temperature, air_pressure):
    """Potential temperature theta = T (p0/p)^kappa via MetPy."""
    t = _ensure_units(air_temperature, "air_temperature")
    p = _ensure_units(air_pressure, "air_pressure")
    out = mpcalc.potential_temperature(p, t)
    return _ordered(out, t).rename("potential_temperature").metpy.dequantify()


def virtual_temperature(air_temperature, specific_humidity):
    """Virtual temperature Tv = T (1 + r/eps) / (1 + r) via MetPy; r from q."""
    t = _ensure_units(air_temperature, "air_temperature")
    q = _ensure_units(specific_humidity, "specific_humidity")
    mr = mpcalc.mixing_ratio_from_specific_humidity(q)
    out = mpcalc.virtual_temperature(t, mr)
    return out.rename("virtual_temperature").metpy.dequantify()


def geopotential_height(geopotential):
    """Geopotential height Z = Phi / g via MetPy's converter."""
    import xarray as xr

    phi = _ensure_units(geopotential, "geopotential")
    if getattr(phi, "name", None) is None:
        phi = phi.rename("geopotential")
    out = mpcalc.geopotential_to_height(phi)
    return out.rename("geopotential_height").metpy.dequantify()


def coriolis_parameter(latitude):
    """Coriolis parameter f = 2 Omega sin(lat) via MetPy."""
    import numpy as np

    import xarray as xr

    lat = (
        latitude
        if isinstance(latitude, xr.DataArray)
        else xr.DataArray(np.asarray(latitude, dtype=float), dims=("lat",))
    )
    lat = lat.copy()
    if not lat.attrs.get("units"):
        lat.attrs["units"] = "degrees"
    out = mpcalc.coriolis_parameter(lat)
    return out.rename("coriolis_parameter").metpy.dequantify()


_EARTH_RADIUS_M = 6.371e6
_MIN_COS_LAT = float(np.cos(np.deg2rad(89.5)))


def _lat_coord(arr):
    for name in ("lat", "latitude"):
        if name in arr.coords:
            return arr.coords[name]
    raise ValueError(
        "no latitude coordinate found (need 'lat'/'latitude' with values in "
        "degrees) for the spherical vorticity/divergence form"
    )


def _lon_coord(arr):
    for name in ("lon", "longitude"):
        if name in arr.coords:
            return arr.coords[name]
    raise ValueError(
        "no longitude coordinate found (need 'lon'/'longitude' with values "
        "in degrees) for the spherical vorticity/divergence form"
    )


def _cos_lat_floor(arr):
    """cos(latitude) on the array's lat dim, floored near the poles."""
    cosphi = np.cos(np.deg2rad(_lat_coord(arr)))
    return cosphi.clip(min=_MIN_COS_LAT)


def _spherical_derivative_terms(u, v):
    """Per-radian wind derivative terms on the sphere (dask-lazy)."""
    _lon_coord(u)
    per_deg_to_per_rad = 180.0 / np.pi
    cosphi = np.cos(np.deg2rad(_lat_coord(u)))
    dvdlam = v.differentiate(_lon_coord(v).name) * per_deg_to_per_rad
    dulam = u.differentiate(_lon_coord(u).name) * per_deg_to_per_rad
    ducosphidphi = (u * cosphi).differentiate(
        _lat_coord(u).name
    ) * per_deg_to_per_rad
    dvcosphidphi = (v * cosphi).differentiate(
        _lat_coord(v).name
    ) * per_deg_to_per_rad
    return dvdlam, dulam, ducosphidphi, dvcosphidphi


def relative_vorticity(eastward_wind, northward_wind):
    """Relative vorticity, spherical form: zeta = (1/(R cos(phi))) * [ dv/dlam - d(u cos(phi))/dphi ] Computed directly (see `_spherical_derivative_terms` for why this replaces mpcalc.vorticity): inputs arrive in canonical m s-1 (the units gate), so the result is s-1."""
    u = _ensure_units(eastward_wind, "eastward_wind")
    v = _ensure_units(northward_wind, "northward_wind")
    dvdlam, _, ducosphidphi, _ = _spherical_derivative_terms(u, v)
    out = (dvdlam - ducosphidphi) / (_EARTH_RADIUS_M * _cos_lat_floor(u))
    return out.rename("relative_vorticity").assign_attrs(units="s-1")


def spherical_divergence(a, b):
    """Horizontal divergence of the horizontal vector (a, b) on the sphere: div = (1/(R cos(phi))) * [ da/dlam + d(b cos(phi))/dphi ] Pole-safe (see `_spherical_derivative_terms`); shared by wind_divergence and moisture_flux_divergence."""
    _, dalam, _, dbcosdphi = _spherical_derivative_terms(a, b)
    return (dalam + dbcosdphi) / (_EARTH_RADIUS_M * _cos_lat_floor(a))


def spherical_gradient(field):
    """(dfield/dx, dfield/dy) on the sphere, pole-safe: d/dx = (1/(R cos(phi))) d/dlam ; d/dy = (1/R) d/dphi"""
    per_deg_to_per_rad = 180.0 / np.pi
    lam = _lon_coord(field)
    phi = _lat_coord(field)
    dfdx = (
        field.differentiate(lam.name)
        * per_deg_to_per_rad
        / (_EARTH_RADIUS_M * _cos_lat_floor(field))
    )
    dfdy = field.differentiate(phi.name) * per_deg_to_per_rad / _EARTH_RADIUS_M
    return dfdx, dfdy


def wind_divergence(eastward_wind, northward_wind):
    """Horizontal divergence, spherical form (see `spherical_divergence`)."""
    u = _ensure_units(eastward_wind, "eastward_wind")
    v = _ensure_units(northward_wind, "northward_wind")
    out = spherical_divergence(u, v)
    return out.rename("divergence").assign_attrs(units="s-1")


def absolute_vorticity(eastward_wind, northward_wind, latitude):
    """Absolute vorticity eta = zeta + f, with f from the latitude role."""
    zeta = relative_vorticity(eastward_wind, northward_wind)
    f = coriolis_parameter(latitude)
    out = zeta + f
    return out.rename("absolute_vorticity").assign_attrs(units="s-1")


def ocean_current_speed(
    eastward_sea_water_velocity, northward_sea_water_velocity
):
    """Surface current speed |V| = sqrt(uo^2 + vo^2) via MetPy."""
    u = _ensure_units(
        eastward_sea_water_velocity, "eastward_sea_water_velocity"
    )
    v = _ensure_units(
        northward_sea_water_velocity, "northward_sea_water_velocity"
    )
    return (
        mpcalc.wind_speed(u, v)
        .rename("ocean_current_speed")
        .metpy.dequantify()
    )


def ocean_current_direction(
    eastward_sea_water_velocity, northward_sea_water_velocity
):
    """Current direction (compass) via MetPy's wind_direction."""
    u = _ensure_units(
        eastward_sea_water_velocity, "eastward_sea_water_velocity"
    )
    v = _ensure_units(
        northward_sea_water_velocity, "northward_sea_water_velocity"
    )
    return (
        mpcalc.wind_direction(u, v)
        .rename("ocean_current_direction")
        .metpy.dequantify()
    )


def equivalent_potential_temperature(
    air_temperature, specific_humidity, air_pressure
):
    """Equivalent (moist) potential temperature theta_e via MetPy."""
    t = _ensure_units(air_temperature, "air_temperature")
    p = _ensure_units(air_pressure, "air_pressure")
    q = _ensure_units(specific_humidity, "specific_humidity")
    td = _ordered(mpcalc.dewpoint_from_specific_humidity(p, q), t)
    out = mpcalc.equivalent_potential_temperature(
        pressure=p, temperature=t, dewpoint=td
    )
    return (
        _ordered(out, t)
        .rename("equivalent_potential_temperature")
        .metpy.dequantify()
    )


def wet_bulb_temperature(air_temperature, specific_humidity, air_pressure):
    """Wet-bulb temperature Tw via MetPy (from T, Td, p)."""
    t = _ensure_units(air_temperature, "air_temperature")
    p = _ensure_units(air_pressure, "air_pressure")
    q = _ensure_units(specific_humidity, "specific_humidity")
    td = _ordered(mpcalc.dewpoint_from_specific_humidity(p, q), t)
    out = mpcalc.wet_bulb_temperature(pressure=p, temperature=t, dewpoint=td)
    return _ordered(out, t).rename("wet_bulb_temperature").metpy.dequantify()


def brunt_vaisala_frequency_squared(
    air_temperature, air_pressure, geopotential, dim
):
    """N^2 = (g/theta) dtheta/dz."""
    import numpy as np

    t = _ensure_units(air_temperature, "air_temperature")
    p = _ensure_units(air_pressure, "air_pressure")
    phi = _ensure_units(geopotential, "geopotential")
    if dim not in t.dims:
        raise ValueError(f"brunt_vaisala_frequency needs a '{dim}' dimension")
    theta = _ordered(mpcalc.potential_temperature(p, t), t)
    z = phi / 9.80665
    dz = (z.diff(dim)).assign_coords({dim: z[dim][1:]})
    dtheta = theta.diff(dim)
    th_mid = 0.5 * (
        theta.isel({dim: slice(0, -1)}).drop_vars(dim, errors="ignore")
        + theta.isel({dim: slice(1, None)}).drop_vars(dim, errors="ignore")
    )
    n2 = (9.80665 / th_mid) * (dtheta / dz)
    out = n2.rename("brunt_vaisala_frequency_squared")
    out.attrs["units"] = "s-2"
    return out


PARCEL_COLUMN_CEILING_HPA = 100.0


def _to_hpa(air_pressure):
    """Return the pressure role in hPa values (the parcel kernel's contract)."""
    p = _ensure_units(air_pressure, "air_pressure")
    u = str(p.attrs.get("units", "")).lower()
    if "kpa" in u:
        return (p / 10.0).assign_attrs(units="hPa")
    if "hpa" in u or "mb" in u or "millibar" in u:
        return p.assign_attrs(units="hPa")
    if "pa" in u or "pascal" in u or "n m-2" in u:
        return (p / 100.0).assign_attrs(units="hPa")
    return p.assign_attrs(units="hPa")


def _profile_arrays(air_temperature, specific_humidity, air_pressure, dim):
    """Ensure required units and validate the vertical dimension is present."""
    import numpy as np

    t = _ensure_units(air_temperature, "air_temperature")
    q = _ensure_units(specific_humidity, "specific_humidity")
    p = _to_hpa(air_pressure)
    if dim not in t.dims:
        raise ValueError(f"parcel product needs a '{dim}' dimension")
    if p.dims != t.dims:
        p = p.broadcast_like(t).transpose(*t.dims)
    if q.dims != t.dims:
        q = q.broadcast_like(t).transpose(*t.dims)
    co = t.coords.get(dim)
    if co is not None and co.size > 1:
        try:
            vals = np.asarray(co.values, dtype=float)
        except (TypeError, ValueError):
            vals = None
        if vals is not None:
            cvals = np.asarray(
                _to_hpa(
                    xr.DataArray(vals, dims=(dim,), attrs=dict(co.attrs))
                ).values,
                dtype=float,
            )
            keep = cvals >= PARCEL_COLUMN_CEILING_HPA
            if keep.sum() >= 2 and not keep.all():
                pos = np.nonzero(keep)[0]
                t = t.isel({dim: pos})
                q = q.isel({dim: pos})
                p = p.isel({dim: pos})
                vals = vals[keep]
            if not bool(np.all(np.diff(vals) < 0)):
                t = t.sortby(dim, ascending=False)
                q = q.sortby(dim, ascending=False)
                p = p.sortby(dim, ascending=False)
    return p, t, q


def _parcel_column(mode, p, t, q):
    """Evaluate one vertical column: return a scalar for the requested product."""
    from metpy.units import units as u

    try:
        if not np.isfinite(t[0]) or not np.isfinite(q[0]):
            return float("nan")
        if mode == "surface_cape":
            if not np.isfinite(p[0]):
                return float("nan")
            m = np.isfinite(p) & np.isfinite(t) & np.isfinite(q)
            if m.sum() < 3:
                return float("nan")
            p, t, q = p[m], t[m], q[m]
            srt = np.argsort(-p, kind="stable")
            p, t, q = p[srt], t[srt], q[srt]
            keep = p >= PARCEL_COLUMN_CEILING_HPA
            if keep.sum() >= 2 and not keep.all():
                p, t, q = p[keep], t[keep], q[keep]
        if mode in ("cape", "cin", "surface_cape"):
            return _parcel_kernel().function(mode, p, t, q)
        P = p * u.hPa
        T = t * u.kelvin
        Q = q * u.dimensionless
        td = mpcalc.dewpoint_from_specific_humidity(P, Q)
        prof = mpcalc.parcel_profile(P, T[0], td[0])
        mag = np.asarray(mpcalc.lifted_index(P, T, prof).magnitude).reshape(-1)
        return float(mag[0])
    except Exception:
        return float("nan")


def _parcel_gufunc(mode, p, t, q):
    """Column kernel for ``xr.apply_ufunc`` with ``vectorize=False``."""
    p = np.asarray(p)
    t = np.asarray(t)
    q = np.asarray(q)
    lead = p.shape[:-1]
    fp = p.reshape(-1, p.shape[-1])
    ft = t.reshape(-1, t.shape[-1])
    fq = q.reshape(-1, q.shape[-1])
    out = np.empty(fp.shape[0], dtype=float)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Interpolation point out of data bounds.*",
            category=UserWarning,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            for i in range(out.shape[0]):
                out[i] = _parcel_column(mode, fp[i], ft[i], fq[i])
    return out.reshape(lead)


def _parcel_chunks(p, dim, splits=4):
    """Chunk sizes for the parcel gufunc (a pure, testable policy)."""
    return {
        d: (int(p.sizes[d]) if d == dim else max(1, int(p.sizes[d]) // splits))
        for d in p.dims
    }


def _parcel_splits():
    """The per-leading-dim split count for the parcel graph."""
    try:
        n = int(os.environ.get("XR_DIAG_PARCEL_SPLITS", "4"))
    except (TypeError, ValueError):
        n = 4
    return max(1, min(n, 64))


def _parcel_field(
    air_temperature,
    specific_humidity,
    air_pressure,
    dim,
    mode,
    out_name,
    units,
):
    """Compute a per-column parcel product over the grid."""
    import functools

    import xarray as xr

    p, t, q = _profile_arrays(
        air_temperature, specific_humidity, air_pressure, dim
    )
    if t.sizes[dim] > 1:
        co = p.coords.get(dim)
        if co is not None and co.size > 1:
            ascending = bool(float(co.values[0]) < float(co.values[-1]))
        else:
            ascending = bool(
                float(np.nanmean(p.isel({dim: 0}).values))
                < float(np.nanmean(p.isel({dim: -1}).values))
            )
        if ascending:
            rev = {dim: slice(None, None, -1)}
            p, t, q = p.isel(rev), t.isel(rev), q.isel(rev)

    kwargs = dict(
        input_core_dims=[[dim], [dim], [dim]],
        output_core_dims=[[]],
        vectorize=False,
        output_dtypes=[float],
    )
    chunks = _parcel_chunks(p, dim, splits=_parcel_splits())
    p, t, q = p.chunk(chunks), t.chunk(chunks), q.chunk(chunks)
    kwargs["dask"] = "parallelized"
    kwargs["dask_gufunc_kwargs"] = {"allow_rechunk": True}

    out = xr.apply_ufunc(
        functools.partial(_parcel_gufunc, mode), p, t, q, **kwargs
    )
    out = out.rename(out_name)
    out.attrs = {"units": units}
    return out


def cape(air_temperature, specific_humidity, air_pressure, dim="plev"):
    """Surface-based CAPE (J/kg) from a T/q/p vertical profile per column."""
    return _parcel_field(
        air_temperature,
        specific_humidity,
        air_pressure,
        dim,
        "cape",
        "convective_available_potential_energy",
        "J/kg",
    )


def cin(air_temperature, specific_humidity, air_pressure, dim="plev"):
    """Surface-based CIN (J/kg) from a T/q/p vertical profile per column."""
    return _parcel_field(
        air_temperature,
        specific_humidity,
        air_pressure,
        dim,
        "cin",
        "convective_inhibition",
        "J/kg",
    )


def lifted_index(air_temperature, specific_humidity, air_pressure, dim="plev"):
    """Lifted index LI = T_env(500 hPa) - T_parcel(500 hPa) (K) per column."""
    return _parcel_field(
        air_temperature,
        specific_humidity,
        air_pressure,
        dim,
        "lifted",
        "lifted_index",
        "K",
    )


def surface_cape(
    air_temperature,
    specific_humidity,
    air_pressure,
    surface_air_pressure,
    surface_air_temperature,
    surface_specific_humidity,
    dim="plev",
):
    """Surface-forced CAPE (J/kg): the parcel starts at the dataset's OWN surface fields (ps/ts/qs), not at the lowest finite archive level."""
    p, t, q = _profile_arrays(
        air_temperature, specific_humidity, air_pressure, dim
    )
    ps = _to_hpa(surface_air_pressure)
    ts = _ensure_units(surface_air_temperature, "air_temperature")
    qs = _ensure_units(surface_specific_humidity, "specific_humidity")
    ref = t.isel({dim: 0})

    def _grid(f):
        return f.broadcast_like(ref).transpose(*ref.dims)

    ps, ts, qs = _grid(ps), _grid(ts), _grid(qs)

    def _strip(f):
        return f.drop_vars(dim) if dim in f.coords else f

    def _prepend(stack, surf):
        surf = surf.expand_dims({dim: 1}).transpose(*stack.dims)
        return xr.concat([surf, stack], dim=dim)

    return _parcel_field(
        _prepend(_strip(t), ts),
        _prepend(_strip(q), qs),
        _prepend(_strip(p), ps),
        dim,
        "surface_cape",
        "surface_convective_available_potential_energy",
        "J/kg",
    )
