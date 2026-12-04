"""Generic any-field climate statistics (target variable selected by the app)."""

import xarray as xr

_GROUPS = {
    "month": "time.month",
    "monthly": "time.month",
    "dayofyear": "time.dayofyear",
    "day": "time.dayofyear",
    "season": "time.season",
    "year": "time.year",
}

_TIME = "time"


def _groupby(variable, freq):
    key = _GROUPS.get(str(freq), freq)
    return variable.groupby(key)


def _check_time(variable):
    if _TIME not in variable.dims:
        raise ValueError(
            f"the selected variable needs a '{_TIME}' dimension "
            f"(got dims {list(variable.dims)})"
        )
    return variable


def _min_samples_mask(variable, freq, min_n):
    """Time-aligned True where the step's calendar group holds >= min_n valid samples."""
    key = _GROUPS.get(str(freq), freq)
    if not str(key).startswith(f"{_TIME}."):
        return None
    counts = variable.groupby(key).count(_TIME)
    gdim = str(key).split(".")[-1]
    labels = getattr(variable[_TIME].dt, gdim)
    return counts.sel({gdim: labels}) >= min_n


def climatology(variable, freq="month"):
    """Climatological mean X_clim = mean(X, same period, over the record)."""
    _check_time(variable)
    out = _groupby(variable, freq).mean(_TIME)
    return out.rename("climatological_mean")


def anomaly(variable, climatology=None, freq="month"):
    """Anomaly = X - X_climatology (preserves the time coordinate)."""
    _check_time(variable)
    g = _groupby(variable, freq)
    internal = climatology is None
    clim = climatology if climatology is not None else g.mean(_TIME)
    out = (g - clim).rename("anomaly")
    if internal:
        mask = _min_samples_mask(variable, freq, 2)
        if mask is not None:
            out = out.where(mask)
    return out


def standardized_anomaly(variable, climatology=None, freq="month"):
    """Standardised anomaly Z = (X - mean) / std (dimensionless)."""
    _check_time(variable)
    g = _groupby(variable, freq)
    internal = climatology is None
    mean = climatology if climatology is not None else g.mean(_TIME)
    std = g.std(_TIME)
    out = ((g - mean) / std).rename("standardized_anomaly")
    if internal:
        mask = _min_samples_mask(variable, freq, 3)
        if mask is not None:
            out = out.where(mask)
    return out


def seasonal_mean(variable, season="DJF", dim="time"):
    """Mean of the selected season (DJF / MAM / JJA / SON) over the record."""
    _check_time(variable)
    season = str(season).upper()
    if season not in ("DJF", "MAM", "JJA", "SON"):
        raise ValueError("season must be one of 'DJF', 'MAM', 'JJA', 'SON'")
    sel = variable.groupby("time.season").mean(dim)
    out = sel.sel(season=season).rename("seasonal_mean")
    out = out.drop_vars("season", errors="ignore")
    return out


def annual_mean(variable, dim="time"):
    """Mean per calendar year (result indexed by 'year')."""
    _check_time(variable)
    out = variable.groupby("time.year").mean(dim)
    return out.rename("annual_mean")


def rolling_mean(variable, window=5, dim="time"):
    """Running mean over a trailing time window (keeps the time axis)."""
    _check_time(variable)
    out = variable.rolling({dim: int(window)}, min_periods=1).mean()
    return out.rename("rolling_mean")


def linear_trend(variable, dim="time"):
    """OLS slope dX/dt (per year) over the record; time axis is collapsed."""
    import numpy as np
    import pandas as pd

    _check_time(variable)
    t = variable[dim].values
    if np.issubdtype(np.asarray(t).dtype, np.datetime64):
        t_sec = (t - t[0]) / np.timedelta64(1, "s")
    else:
        try:
            t0 = t[0]
            t_sec = np.array(
                [
                    86400.0 * d.days + d.seconds + d.microseconds / 1e6
                    for d in (ti - t0 for ti in t)
                ],
                dtype=float,
            )
        except (TypeError, AttributeError):
            t = pd.to_datetime(t)
            t_sec = (t - t[0]).total_seconds().to_numpy()
    t_years = np.asarray(t_sec, dtype=float) / (365.25 * 86400.0)
    x = xr.DataArray(t_years, dims=(dim,), coords={dim: variable[dim]})
    xc = x - x.mean()
    valid = np.isfinite(variable)
    complete = valid.all(dim)
    fast = (variable * xc).sum(dim) / (xc**2).sum()
    if bool(complete.all()):
        slope = fast
    else:
        vmean = variable.where(valid).mean(dim)
        a = (variable - vmean).where(valid)
        xv = xc.where(valid)
        num = (a * xc).sum(dim)
        den = ((xv - xv.mean(dim)) ** 2).sum(dim)
        masked = num / den.where(valid.sum(dim) > 1)
        slope = fast.where(complete, masked)
    out = slope.rename("linear_trend")
    out.attrs["units"] = f"{variable.attrs.get('units', '')} year-1"
    return out


def percentile(variable, p=90, dim="time"):
    """Value below which p% of the record falls (time axis collapsed)."""
    _check_time(variable)
    out = (
        variable.quantile(float(p) / 100.0, dim=dim)
        .drop_vars("quantile", errors="ignore")
        .rename("percentile")
    )
    out.attrs["units"] = variable.attrs.get("units", "")
    return out


def extreme_frequency(variable, threshold=None, dim="time"):
    """Number of times X exceeds `threshold` (default: 95th percentile)."""
    import numpy as np

    _check_time(variable)
    if threshold is None:
        threshold = float(np.nanpercentile(variable.values, 95))
    exceed = variable.where(variable > threshold).notnull()
    out = exceed.sum(dim).rename("extreme_frequency")
    out.attrs["units"] = "count"
    return out
