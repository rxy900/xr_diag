"""Pre-computation validation of role inputs (units + value range)."""

import numpy as np

try:
    from metpy.units import units as _mu
except Exception:
    _mu = None

ROLE_UNITS = {
    "air_temperature": ["K"],
    "air_temperature_max": ["K"],
    "air_temperature_min": ["K"],
    "eastward_wind": ["m s-1"],
    "northward_wind": ["m s-1"],
    "specific_humidity": ["kg kg-1"],
    "air_pressure": ["hPa"],
    "geopotential": ["m2 s-2"],
    "geopotential_height": ["m"],
    "latitude": ["degrees"],
    "longitude": ["degrees"],
    "precipitation": ["mm", "kg m-2"],
    "surface_air_pressure": ["hPa"],
    "surface_air_temperature": ["K"],
    "surface_specific_humidity": ["kg kg-1"],
}

ROLE_RANGES = {
    "air_temperature": (-100.0, 400.0),
    "air_temperature_max": (-100.0, 400.0),
    "air_temperature_min": (-150.0, 400.0),
    "eastward_wind": (-200.0, 200.0),
    "northward_wind": (-200.0, 200.0),
    "specific_humidity": (0.0, 0.05),
    "air_pressure": (0.0, 1150.0),
    "geopotential": (-1.0e4, 1.2e6),
    "geopotential_height": (0.0, 1.2e5),
    "latitude": (-90.0, 90.0),
    "longitude": (-400.0, 400.0),
    "precipitation": (0.0, 1.0e4),
    "surface_air_pressure": (400.0, 1150.0),
    "surface_air_temperature": (-100.0, 400.0),
    "surface_specific_humidity": (0.0, 0.05),
}


def _units_of(arr):
    """Return the variable's own units attribute (or None)."""
    u = arr.attrs.get("units")
    if u is None:
        return None
    u = str(u)
    return u if u.strip() and u.strip().lower() != "none" else None


def _dim_compatible(u_str, expected_units):
    """True if u_str shares a dimension with at least one expected unit."""
    if _mu is None:
        return None
    try:
        ud = _mu.Unit(u_str).dimensionality
    except Exception:
        return None
    for e in expected_units:
        try:
            if ud == _mu.Unit(e).dimensionality:
                return True
        except Exception:
            continue
    return False


def _finite_sample(arr, limit=100000):
    """Return a bounded numpy array of finite values for the range check."""
    try:
        from dask.array import Array as _DaskArray

        if isinstance(arr.data, _DaskArray):
            dims = list(arr.dims)
            n = 1
            for d in dims:
                n *= arr.sizes[d]
            if n > limit:
                per = max(1, int(limit ** (1.0 / len(dims))))
                sel = {d: slice(0, min(arr.sizes[d], per)) for d in dims}
                arr = arr.isel(sel)
    except ImportError:
        pass
    vals = np.asarray(arr.values, dtype=float)
    return vals[np.isfinite(vals)]


def _in_range(arr, canonical, lo, hi):
    """Return (is_ok, values_string) after converting to the canonical unit."""
    u = _units_of(arr)
    vals = _finite_sample(arr)
    if vals.size == 0:
        return True, "no finite values"
    if vals.size == 0:
        return True, "no finite values"
    if u is not None and _mu is not None:
        try:
            vals = np.asarray(
                _mu.Quantity(vals, u).to(canonical).magnitude, dtype=float
            )
        except Exception:
            pass
    if float(vals.min()) < lo or float(vals.max()) > hi:
        return False, f"[{vals.min():.3g}, {vals.max():.3g}]"
    return True, f"[{vals.min():.3g}, {vals.max():.3g}]"


UNITS_REQUIRED = {"geopotential"}


def check_role(role, arr):
    """Return a list of issue strings for a single role input (empty == OK)."""
    issues = []
    if role not in ROLE_UNITS:
        return issues
    expected = ROLE_UNITS[role]
    canonical = expected[0]
    u = _units_of(arr)
    if u is None:
        if role in UNITS_REQUIRED:
            issues.append(
                f"role '{role}': no units attribute (required for this role: "
                f"expected one of {expected}); set ds[name].attrs['units']"
            )
            return issues
        pass
    else:
        ok = _dim_compatible(u, expected)
        if ok is False:
            issues.append(
                f"role '{role}': units '{u}' are not compatible with {expected}"
            )
    lo, hi = ROLE_RANGES[role]
    ok, span = _in_range(arr, canonical, lo, hi)
    if not ok:
        issues.append(
            f"role '{role}': value range {span} outside expected [{lo}, {hi}] {canonical}"
        )
    return issues


def check_recipe(recipe, role_map):
    """Validate every role the recipe needs."""
    issues = []
    for need in recipe.needs:
        if need.role not in role_map:
            continue
        issues.extend(check_role(need.role, role_map[need.role]))
    return issues


def check_output_range(recipe, out):
    """Post-compute physical-plausibility check of a derived product."""
    rng = getattr(recipe, "valid_range", None)
    if not rng or len(rng) != 2:
        return []
    lo, hi = float(rng[0]), float(rng[1])
    vals = _finite_sample(out)
    if vals.size == 0:
        return []
    canonical = recipe.produces.units or None
    u = _units_of(out)
    if u is not None and canonical is not None and _mu is not None:
        try:
            vals = np.asarray(
                _mu.Quantity(vals, u).to(canonical).magnitude, dtype=float
            )
        except Exception:
            pass
    if float(vals.min()) < lo or float(vals.max()) > hi:
        return [
            f"product '{recipe.id}': values [{vals.min():.3g}, {vals.max():.3g}] "
            f"outside expected range [{lo:g}, {hi:g}] {canonical or ''}".rstrip()
        ]
    return []
