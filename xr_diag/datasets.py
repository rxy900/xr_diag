"""Example / catalog-backed dataset loaders for the widget UI."""

import numpy as np
import xarray as xr

CATALOG = "/g/data/wb00/catalog/v2/esm/catalog.json"
WB_ALIASES = {
    "u": "eastward_wind",
    "v": "northward_wind",
    "t": "air_temperature",
    "q": "specific_humidity",
    "z": "geopotential",
}

ERA5_CATALOG = "/g/data/rt52/catalog/v2/esm/catalog.json"


def cmip5_demo_dataset(ntime=6):
    """Synthetic CMIP5-shaped multi-level slice (CF metadata, CMOR names)."""
    import pandas as pd

    lat = np.linspace(-60.0, 60.0, 9)
    lon = np.linspace(120.0, 240.0, 12)
    plev = np.array(
        [
            100000.0,
            92500.0,
            85000.0,
            70000.0,
            60000.0,
            50000.0,
            40000.0,
            30000.0,
        ]
    )
    time = pd.date_range("2000-01-01", periods=ntime, freq="MS")
    rng = np.random.default_rng(1)
    shape = (ntime, plev.size, lat.size, lon.size)

    def field(base, noise, lat_gradient=0.0):
        prof = np.asarray(base, dtype=float)[None, :, None, None]
        grad = (lat_gradient * np.abs(lat) / 60.0)[None, None, :, None]
        vals = prof + grad + rng.standard_normal(shape) * noise
        return vals

    ds = xr.Dataset(
        dict(
            ua=(
                ("time", "plev", "lat", "lon"),
                field([4.0, 7.0, 11.0, 16.0, 22.0, 28.0, 34.0, 40.0], 1.0),
                {
                    "standard_name": "eastward_wind",
                    "units": "m s-1",
                    "long_name": "Eastward Wind",
                },
            ),
            va=(
                ("time", "plev", "lat", "lon"),
                field([1.5, 1.2, 1.0, 0.5, -0.5, -2.0, -4.0, -6.0], 1.0),
                {
                    "standard_name": "northward_wind",
                    "units": "m s-1",
                    "long_name": "Northward Wind",
                },
            ),
            ta=(
                ("time", "plev", "lat", "lon"),
                field(
                    [288.0, 284.5, 281.0, 274.5, 267.0, 257.0, 245.0, 230.0],
                    0.5,
                    lat_gradient=25.0,
                ),
                {
                    "standard_name": "air_temperature",
                    "units": "K",
                    "long_name": "Air Temperature",
                },
            ),
            hus=(
                ("time", "plev", "lat", "lon"),
                np.clip(
                    np.asarray(
                        [
                            7.5e-3,
                            6.2e-3,
                            5.0e-3,
                            3.5e-3,
                            2.3e-3,
                            1.4e-3,
                            7e-4,
                            2e-4,
                        ]
                    )[None, :, None, None]
                    * (1.0 + 0.05 * rng.standard_normal(shape)),
                    0.0,
                    None,
                ),
                {
                    "standard_name": "specific_humidity",
                    "units": "1",
                    "long_name": "Specific Humidity",
                },
            ),
        ),
        coords=dict(
            time=("time", time),
            plev=(
                "plev",
                plev,
                {
                    "standard_name": "air_pressure",
                    "units": "Pa",
                    "long_name": "pressure",
                    "axis": "Z",
                    "positive": "down",
                },
            ),
            lat=(
                "lat",
                lat,
                {"standard_name": "latitude", "units": "degrees_north"},
            ),
            lon=(
                "lon",
                lon,
                {"standard_name": "longitude", "units": "degrees_east"},
            ),
        ),
    )
    return ds


def demo_dataset():
    """Small synthetic multi-level atmosphere slice (CF metadata)."""
    nt, ny, nx = 2, 6, 8
    lat = np.linspace(-30, 30, ny)
    lon = np.linspace(100, 160, nx)
    lev = np.array([850.0, 500.0])
    rng = np.random.default_rng(0)
    shape = (nt, len(lev), ny, nx)

    def f(base, scale):
        return np.asarray(base + rng.standard_normal(shape) * scale)

    ds = xr.Dataset(
        dict(
            u=(
                ("time", "plev", "lat", "lon"),
                f(0.0, 1.0),
                {"standard_name": "eastward_wind", "units": "m s-1"},
            ),
            v=(
                ("time", "plev", "lat", "lon"),
                f(0.0, 1.0),
                {"standard_name": "northward_wind", "units": "m s-1"},
            ),
            t=(
                ("time", "plev", "lat", "lon"),
                f(280.0, 1.0),
                {"standard_name": "air_temperature", "units": "K"},
            ),
            q=(
                ("time", "plev", "lat", "lon"),
                f(5e-3, 1e-4),
                {"standard_name": "specific_humidity", "units": "1"},
            ),
            p=(
                ("time", "plev", "lat", "lon"),
                np.broadcast_to(lev[None, :, None, None], shape),
                {"standard_name": "air_pressure", "units": "hPa"},
            ),
        ),
        coords=dict(
            time=np.arange(nt),
            plev=("plev", lev),
            lat=("lat", lat),
            lon=("lon", lon),
        ),
    )
    ds["plev"].attrs["units"] = "hPa"
    return ds


def wb00_example(
    variables=("u", "v", "t", "q", "z"),
    resolution="5.625deg",
    ntime=16,
    time_range=None,
):
    """A small, real WeatherBench slice from the WB00 catalog."""
    from xr_diag.intake_loader import load_esm_dataset

    ds, _ = load_esm_dataset(
        CATALOG,
        variables=list(variables),
        resolution=resolution,
        file_type="f",
        time_range=time_range,
    )
    if "time" in ds.dims and ds.sizes["time"] > ntime:
        ds = ds.isel(time=slice(0, ntime))
    return ds


def load_wb00_full(variables, resolution, year):
    """Load a full WB00 selection via intake-esm."""
    from xr_diag.intake_loader import load_esm_dataset

    ds, _ = load_esm_dataset(
        CATALOG,
        variables=list(variables),
        resolution=resolution,
        file_type="f",
        time_range=str(year),
    )
    return ds


def era5_example(
    variables=("u", "v", "t", "q", "z"),
    ntime=12,
    levels=(100, 200, 500, 850),
    grid_step=8,
    time_range=None,
):
    """A small real ERA5 pressure-level slice from the RT52 catalog."""
    from xr_diag.intake_loader import load_esm_dataset, available_time_ranges

    if time_range is None:
        ranges = available_time_ranges(
            ERA5_CATALOG,
            variable=variables[0],
            file_type="f",
            product="era5-reanalysis",
            levtype="pl",
            stream="oper",
        )
        time_range = ranges[-1] if ranges else None
    ds, _ = load_esm_dataset(
        ERA5_CATALOG,
        variables=list(variables),
        file_type="f",
        product="era5-reanalysis",
        levtype="pl",
        stream="oper",
        time_range=time_range,
        reduce={"time": ntime, "levels": list(levels), "grid_step": grid_step},
    )
    return ds


def _barra_stack_spec():
    from xr_diag.canonical.loader import load_table

    fam = load_table().families["barra2"]
    return {cls: s.model_dump() for cls, s in fam.stack.items()}


def barra_demo_dataset(ntime=4):
    """Synthetic BARRA2-raw-shaped collection, stacked per the family spec."""
    import pandas as pd

    from xr_diag.intake_loader import stack_levels

    lat = np.linspace(-45.0, 45.0, 7)
    lon = np.linspace(110.0, 180.0, 10)
    time = pd.date_range("2010-01-01", periods=ntime, freq="6h")
    lev = np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 300.0])
    rng = np.random.default_rng(7)
    shape = (ntime, lat.size, lon.size)

    def field2d(base, noise, gradient=0.0):
        prof = base
        grad = (gradient * np.abs(lat) / 45.0)[None, :, None]
        return prof + grad + rng.standard_normal(shape) * noise

    ds = xr.Dataset(
        coords=dict(
            time=("time", time),
            lat=(
                "lat",
                lat,
                {"standard_name": "latitude", "units": "degrees_north"},
            ),
            lon=(
                "lon",
                lon,
                {"standard_name": "longitude", "units": "degrees_east"},
            ),
        )
    )
    t_prof = {
        1000: 288.0,
        925: 284.5,
        850: 281.0,
        700: 274.5,
        500: 262.0,
        300: 232.0,
    }
    q_prof = {
        1000: 8e-3,
        925: 6.5e-3,
        850: 5.2e-3,
        700: 3.4e-3,
        500: 1.9e-3,
        300: 3e-4,
    }
    u_prof = {1000: 3.0, 925: 6.0, 850: 9.0, 700: 14.0, 500: 22.0, 300: 34.0}
    v_prof = {1000: 1.0, 925: 1.0, 850: 0.5, 700: -0.5, 500: -2.0, 300: -4.0}
    z_prof = {850: 1500.0, 500: 5600.0}
    for lv in lev:
        name = int(lv)
        ds[f"ta{name}"] = (
            ("time", "lat", "lon"),
            field2d(t_prof[name], 0.4, gradient=20.0),
            {"standard_name": "air_temperature", "units": "K"},
        )
        ds[f"ua{name}"] = (
            ("time", "lat", "lon"),
            field2d(u_prof[name], 1.0),
            {"standard_name": "eastward_wind", "units": "m s-1"},
        )
        ds[f"va{name}"] = (
            ("time", "lat", "lon"),
            field2d(v_prof[name], 1.0),
            {"standard_name": "northward_wind", "units": "m s-1"},
        )
        ds[f"hus{name}"] = (
            ("time", "lat", "lon"),
            np.clip(field2d(q_prof[name], q_prof[name] * 0.05), 0.0, None),
            {"standard_name": "specific_humidity", "units": "1"},
        )
    for lv, z in z_prof.items():
        ds[f"zg{int(lv)}"] = (
            ("time", "lat", "lon"),
            field2d(z, 30.0),
            {"standard_name": "geopotential_height", "units": "m"},
        )
    ds["ta100m"] = (
        ("time", "lat", "lon"),
        field2d(286.0, 0.4),
        {"standard_name": "air_temperature", "units": "K"},
    )
    ds["tas"] = (
        ("time", "lat", "lon"),
        field2d(287.0, 0.4, gradient=20.0),
        {"standard_name": "air_temperature", "units": "K"},
    )
    return stack_levels(ds, _barra_stack_spec())


def barra_example(
    project="ob53",
    stems=("ta", "ua", "va", "hus", "zg"),
    ntime=6,
    grid_step=4,
    catalog=None,
    time=None,
):
    """A small, level-stacked real BARRA2 slice (ob53, dk92 catalog)."""
    from xr_diag.intake_loader import load_barra_dataset

    ds, _ = load_barra_dataset(
        "barra2",
        project,
        stems=list(stems),
        ntime=ntime,
        grid_step=grid_step,
        catalog=catalog,
        time=time,
    )
    return ds


def barpa_example(
    project="py18",
    stems=("ta", "ua", "va", "hus", "zg"),
    ntime=6,
    grid_step=4,
    catalog=None,
    time=None,
):
    """A small, level-stacked real BARPA slice (py18, dk92 catalog)."""
    from xr_diag.intake_loader import load_barra_dataset

    ds, _ = load_barra_dataset(
        "barpa",
        project,
        stems=list(stems),
        ntime=ntime,
        grid_step=grid_step,
        catalog=catalog,
        time=time,
    )
    return ds


def cmip5_example(
    project="rr3",
    variables=("ua", "va", "ta", "hus"),
    ntime=6,
    grid_step=4,
    model=None,
    catalog=None,
):
    """A small, real CMIP5 slice (one file per variable) from the dk92 catalog."""
    from xr_diag.intake_loader import load_cmip5_dataset

    ds, _ = load_cmip5_dataset(
        project,
        variables=list(variables),
        ntime=ntime,
        grid_step=grid_step,
        model=model,
        catalog=catalog,
    )
    return ds
