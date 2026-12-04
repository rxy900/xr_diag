"""Named DataArray -> DataArray normalisations for the canonical variable map."""

WATER_DENSITY = 1000.0
G0 = 9.80665


def zg_to_geopotential(da):
    """Geopotential height z (m) -> geopotential Phi = g0 * z (m2 s-2)."""
    out = da * G0
    out = out.assign_attrs(dict(da.attrs))
    out.attrs["units"] = "m2 s-2"
    return out


def wb00_tp_amount(da):
    """WeatherBench total precipitation: EMPIRICALLY per-step hourly totals in metres, NOT accumulated (verified on the 2016 5.625 deg file: 8784 hourly steps, non-monotonic series at wet cells, ~50 % negative backward differences, zonal-mean structure = ITCZ displaced north in January, max 33.4 mm/h)."""
    out = (da.clip(min=0) * WATER_DENSITY).assign_attrs(dict(da.attrs))
    out.attrs["units"] = "mm"
    return out


def era5_tp_deaccumulate(da):
    """ERA5 total precipitation: accumulated metres of water -> kg m-2 amounts."""
    out = (da - da.shift(time=1)) * WATER_DENSITY
    out = out.assign_attrs(dict(da.attrs))
    out.attrs["units"] = "kg m-2"
    return out


def wrf_theta_perturbation(da):
    """WRF 'T' stores the potential-temperature perturbation (theta - 300 K)."""
    out = da + 300.0
    out = out.assign_attrs(dict(da.attrs))
    out.attrs["units"] = "K"
    return out


BUILTIN_TRANSFORMS = {
    "era5_tp_deaccumulate": era5_tp_deaccumulate,
    "wb00_tp_amount": wb00_tp_amount,
    "wrf_theta_perturbation": wrf_theta_perturbation,
    "zg_to_geopotential": zg_to_geopotential,
}


def resolve_transform(name):
    """Return the callable for a builtin name or dotted path, else None."""
    if name in BUILTIN_TRANSFORMS:
        return BUILTIN_TRANSFORMS[name]
    if "." in name:
        try:
            import importlib

            module, _, attr = name.rpartition(".")
            func = getattr(importlib.import_module(module), attr)
            return func if callable(func) else None
        except Exception:
            return None
    return None
