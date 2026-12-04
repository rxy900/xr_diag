"""Load an xarray Dataset from an intake-esm catalog."""

import os
import re

import numpy as np
import pandas as pd
import xarray as xr


def list_selections(
    catalog_path,
    file_type=None,
    resolution=None,
    product=None,
    levtype=None,
    stream=None,
):
    """Return a pandas DataFrame of the catalog's selection columns."""
    cat = _open(catalog_path)
    df = cat.df
    if file_type is not None:
        df = df[df["file_type"] == file_type]
    if resolution is not None:
        df = df[df["resolution"] == resolution]
    if product is not None:
        df = df[df["product"] == product]
    if levtype is not None:
        df = df[df["levtype"] == levtype]
    if stream is not None:
        df = df[df["stream"] == stream]
    return df


def available_variables(
    catalog_path,
    file_type=None,
    resolution=None,
    product=None,
    levtype=None,
    stream=None,
):
    df = list_selections(
        catalog_path,
        file_type=file_type,
        resolution=resolution,
        product=product,
        levtype=levtype,
        stream=stream,
    )
    return sorted(df["variable"].unique())


def available_time_ranges(
    catalog_path,
    variable=None,
    file_type=None,
    resolution=None,
    product=None,
    levtype=None,
    stream=None,
):
    df = list_selections(
        catalog_path,
        file_type=file_type,
        resolution=resolution,
        product=product,
        levtype=levtype,
        stream=stream,
    )
    if variable is not None:
        df = df[df["variable"] == variable]
    return sorted(df["time_range"].unique())


def _open(catalog_path):
    import intake_esm

    return intake_esm.esm_datastore(catalog_path)


def _open_paths(paths, chunks=None):
    ds_list = []
    for p in sorted(set(paths)):
        try:
            ds_list.append(xr.open_dataset(p, chunks=chunks))
        except Exception:
            ds_list.append(
                xr.open_dataset(p, engine="h5netcdf", chunks=chunks)
            )
    return ds_list


def _read_paths(paths, decode_cf=True, chunks=None):
    merged = xr.merge(_open_paths(paths, chunks), compat="override")
    if decode_cf:
        merged = xr.decode_cf(merged)
    return merged


def _grid_key(ds):
    """Exact horizontal-grid fingerprint: coord spellings + the full lat/lon label arrays (the UM C-grid staggering differs by a half cell AND by size, so label-exact grouping separates the families that an outer merge would interleave into a padded union)."""
    lat = ds["lat"] if "lat" in ds.coords else ds["latitude"]
    lon = ds["lon"] if "lon" in ds.coords else ds["longitude"]
    return (lat.name, lon.name, tuple(lat.values), tuple(lon.values))


def _merge_cmip6(ds_list):
    """Merge per-variable CMIP6 datasets, de-staggering UM C-grid families."""
    if len(ds_list) < 2:
        return xr.merge(ds_list, compat="override")
    keyed = {}
    for ds in ds_list:
        keyed.setdefault(_grid_key(ds), []).append(ds)
    if len(keyed) == 1:
        return xr.merge(ds_list, compat="override")
    if len(keyed) > 2:
        raise ValueError(
            f"{len(keyed)} distinct grids across the selected CMIP6 "
            "files (expected the two UM C-grid families at most); "
            "refusing to merge"
        )
    fams = sorted(
        keyed.values(),
        key=lambda g: (
            -len(g),
            next(i for i, d in enumerate(ds_list) if d is g[0]),
        ),
    )
    ref = xr.merge(fams[0], compat="override")
    other = xr.merge(fams[1], compat="override")
    lat_name = "lat" if "lat" in ref.coords else "latitude"
    lon_name = "lon" if "lon" in ref.coords else "longitude"
    bounds = [
        v
        for v in other.data_vars
        if v.endswith("_bnds") or v.endswith("_bounds")
    ]
    if bounds:
        other = other.drop_vars(bounds)
    olat = other[lat_name].values
    olon = other[lon_name].values
    rlat = ref[lat_name].values
    rlon = ref[lon_name].values
    if rlat.min() < olat.min() - 1e-6 or rlat.max() > olat.max() + 1e-6:
        raise ValueError(
            "de-staggering requires the reference grid to lie inside "
            f"the source grid (lat {rlat.min()}..{rlat.max()} vs "
            f"source {olat.min()}..{olat.max()})"
        )
    if rlon.max() > olon.max() + 1e-6:
        first = other.isel({lon_name: 0}).assign_coords(
            {lon_name: [olon[0] + 360.0]}
        )
        other = xr.concat([other, first], dim=lon_name)
    interp = other.interp(
        {lat_name: rlat, lon_name: rlon}, method="linear"
    )
    return xr.merge([ref, interp], compat="override", join="exact")


def _normalize_grid(ds):
    """Rename latitude/longitude -> lat/lon so the pipeline is source-agnostic."""
    if "lat" not in ds.dims and "latitude" in ds.dims:
        ds = ds.rename({"latitude": "lat"})
    if "lon" not in ds.dims and "longitude" in ds.dims:
        ds = ds.rename({"longitude": "lon"})

    if "level" in ds.coords and "air_pressure" not in ds.data_vars:
        ds["level"].attrs.setdefault(
            "units", ds["level"].attrs.get("units", "millibars")
        )

    if "z" in ds.data_vars:
        ds["z"].attrs.setdefault("units", ds["z"].attrs.get("units", "m2 s-2"))

    for qname in ("q", "hus", "specific_humidity"):
        if qname in ds.data_vars and ds[qname].dtype.kind == "f":
            ds[qname] = ds[qname].clip(min=0)
    return ds


def _apply_reduce(ds, reduce):
    """Reduce a (possibly huge) dask-backed dataset to a small in-memory slice."""
    if not reduce:
        return ds

    if reduce.get("time"):
        n = reduce["time"]
        if "time" in ds.dims and ds.sizes["time"] > n:
            idx = np.linspace(0, ds.sizes["time"] - 1, n).astype(int)
            ds = ds.isel(time=idx)

    level_dims = [
        d for d in ("level", "lev", "plev", "isobaricInhPa") if d in ds.dims
    ]
    if level_dims:
        ln = level_dims[0]
        if reduce.get("levels"):
            keep = [
                lv for lv in reduce["levels"] if lv in ds.coords[ln].values
            ]
            ds = ds.sel({ln: keep})
        elif reduce.get("max_levels"):
            ds = ds.isel({ln: slice(0, reduce["max_levels"])})

    if reduce.get("grid_step"):
        step = reduce["grid_step"]
        for d in ("lat", "latitude", "lon", "longitude"):
            if d in ds.dims:
                ds = ds.isel({d: slice(None, None, step)})

    if reduce.get("region"):
        for key, (lo, hi) in reduce["region"].items():
            if key in ds.dims and key in ds.coords:
                mask = (ds.coords[key] >= lo) & (ds.coords[key] <= hi)
                ds = ds.sel({key: ds.coords[key][mask]})

    return ds


def load_esm_dataset(
    catalog_path,
    variables=None,
    resolution=None,
    file_type=None,
    time_range=None,
    product=None,
    levtype=None,
    stream=None,
    decode_cf=True,
    reduce=None,
    normalize_grid=True,
    chunks=None,
    distributed=False,
):
    """Load a selected subset of an intake-esm catalog into one Dataset."""
    df = list_selections(
        catalog_path,
        file_type=file_type,
        resolution=resolution,
        product=product,
        levtype=levtype,
        stream=stream,
    )
    if variables is not None:
        df = df[df["variable"].isin(variables)]
    if time_range is not None:
        df = df[df["time_range"] == time_range]
    if len(df) == 0:
        raise ValueError(
            "no files matched selection. Try list_selections() to see options."
        )
    if time_range is None:
        df = df[df.time_range == sorted(df.time_range.unique())[0]]

    if reduce:
        chunks = (
            chunks
            if chunks is not None
            else {
                "time": 1,
                "level": 1,
                "lev": 1,
                "plev": 1,
                "isobaricInhPa": 1,
            }
        )
    ds = _read_paths(df["path"].tolist(), decode_cf=False, chunks=chunks)
    ds = _apply_reduce(ds, reduce)
    if normalize_grid:
        ds = _normalize_grid(ds)
    if decode_cf:
        ds = xr.decode_cf(ds)
    if reduce:
        ds = _materialize(ds, distributed)
    m = re.search(r"/g/data/([^/]+)/", catalog_path)
    if m:
        ds.attrs.setdefault("nci_project", m.group(1))
    return ds, df


def _materialize(ds, distributed):
    """Bring a dask-backed (reduced) dataset into memory."""
    if not distributed:
        return ds.load()
    from dask.distributed import Client, LocalCluster

    cluster = LocalCluster(
        processes=False,
        n_workers=int(distributed) if isinstance(distributed, int) else 4,
        threads_per_worker=1,
    )
    client = Client(cluster)
    try:
        return ds.compute(scheduler="distributed")
    finally:
        client.close()
        cluster.close()


_CMIP5_ESM_ROOT = "/g/data/dk92/catalog/v2/esm"
_CMIP5_MODEL_PREFERENCE = ("ACCESS1-3", "ACCESS1-0", "ACCESS1.3", "ACCESS1.0")


def find_family_catalog(family, project, catalog=None, root=None):
    """Return the esm catalog path for a dk92-published collection."""
    if catalog:
        return catalog
    root = root or _CMIP5_ESM_ROOT
    candidates = [
        f"{root}/{family}-{project}/catalog.json",
        f"{root}/{family}-{project}.json",
        f"{root}/{project}/catalog.json",
        f"{root}/catalog.json",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise ValueError(
        f"no esm catalog found for {family}-{project} (tried: {candidates}). "
        f"Run `ls {root}` on GADI, then pass the catalog path via catalog= "
        "(or fix find_family_catalog's candidates)."
    )


def find_cmip5_catalog(project, catalog=None):
    """CMIP5 flavour of :func:`find_family_catalog` (kept for callers/tests)."""
    return find_family_catalog("cmip5", project, catalog=catalog)


def _facet_col(df, names):
    return next((c for c in names if c in df.columns), None)


def _time_covering_mask(df, time):
    """(mask, column) of the rows whose 'lo-hi' span covers ``time``."""
    tr_col = _facet_col(df, ("time_range", "period", "date_range"))
    if tr_col is None:
        return None, None

    def _covers(tr):
        tr = str(tr)
        lo, _, hi = tr.partition("-")
        lo, hi = lo.strip(), (hi or lo).strip()
        return lo <= time <= hi

    return df[tr_col].map(_covers), tr_col


def select_cmip5_rows(
    df,
    variables,
    experiment="historical",
    frequency="mon",
    ensemble="r1i1p1",
    project=None,
    model=None,
    prefer_models=None,
    project_candidates=None,
    time=None,
):
    """Select one row per requested variable from a single consistent model."""
    var_col = _facet_col(
        df, ("variable", "variables", "var", "variable_id", "var_id")
    )
    path_col = _facet_col(
        df, ("path", "file", "file_path", "uri", "file_url", "dataset_path")
    )
    if var_col is None or path_col is None:
        raise ValueError(
            f"catalog lacks variable/path columns (columns: {list(df.columns)})"
        )
    wanted = list(dict.fromkeys(variables))
    out = df[df[var_col].isin(wanted)]
    if out.empty:
        raise ValueError(
            f"no catalog rows for variables {wanted} (available include "
            f"{sorted(map(str, df[var_col].unique()))[:12]}...)"
        )
    info = {}
    facets = [
        (("experiment", "experiment_id"), (experiment,), "experiment"),
        (
            ("frequency", "table_id", "mip_table"),
            (frequency, "Amon" if frequency == "mon" else None),
            "frequency",
        ),
        (
            ("ensemble", "ensemble_id", "member", "member_id"),
            (ensemble,),
            "ensemble",
        ),
        (("realm", "modeling_realm"), ("atmos",), "realm"),
        (
            ("project", "project_id"),
            tuple(
                dict.fromkeys(
                    [project, f"cmip5-{project}" if project else None]
                    + list(project_candidates or ())
                )
            ),
            "project",
        ),
    ]
    for names, values, label in facets:
        col = _facet_col(out, names)
        if col is None:
            continue
        uniq = set(out[col].unique())
        hit = next((v for v in values if v is not None and v in uniq), None)
        if hit is not None:
            out = out[out[col] == hit]
            info[label] = hit
    if time is not None:
        mask, _tr_col = _time_covering_mask(out, time)
        if mask is not None:
            out = out[mask]
            if out.empty:
                raise ValueError(
                    f"no catalog rows cover time {time!r} after faceting ({info})"
                )
            info["time"] = time
    model_col = _facet_col(
        out, ("model", "model_id", "source_id", "project_id")
    )
    if model is not None and model_col is not None:
        if model not in set(out[model_col].unique()):
            raise ValueError(
                f"model {model!r} has no rows for {wanted} after faceting "
                f"(info so far: {info})"
            )
        out = out[out[model_col] == model]
        info["model"] = model
    elif model_col is not None:
        coverage = {
            m: set(sub[var_col].unique()) for m, sub in out.groupby(model_col)
        }
        have_all = sorted(m for m, vs in coverage.items() if set(wanted) <= vs)
        if not have_all:
            raise ValueError(
                f"no single model provides all of {wanted} (per-model "
                f"coverage: { {m: sorted(vs) for m, vs in coverage.items()} })"
            )
        prefer = (
            prefer_models
            if prefer_models is not None
            else _CMIP5_MODEL_PREFERENCE
        )
        chosen = next((m for m in prefer if m in have_all), have_all[0])
        out = out[out[model_col] == chosen]
        info["model"] = chosen
    sort_cols = [
        c for c in ("time_range", "period", "version") if c in out.columns
    ]
    if sort_cols:
        out = out.sort_values(sort_cols)
    missing = [v for v in wanted if not (out[var_col] == v).any()]
    if missing:
        raise ValueError(
            f"variables {missing} unavailable after faceting ({info})"
        )
    paths = []
    for v in wanted:
        sub = out[out[var_col] == v]
        p = sub.iloc[-1][path_col]
        paths.append(p)
    return paths, info


def load_cmip5_dataset(
    project,
    variables=("ua", "va", "ta", "hus"),
    experiment="historical",
    frequency="mon",
    ensemble="r1i1p1",
    model=None,
    ntime=6,
    grid_step=4,
    reduce=None,
    catalog=None,
    time=None,
):
    """Load a small, consistent CMIP5 slice merged into one Dataset."""
    cat_path = find_cmip5_catalog(project, catalog)
    df = _open(cat_path).df
    paths, info = select_cmip5_rows(
        df,
        variables,
        experiment=experiment,
        frequency=frequency,
        ensemble=ensemble,
        project=project,
        model=model,
        time=time,
    )
    red = (
        reduce
        if reduce is not None
        else {"time": ntime, "grid_step": grid_step}
    )
    chunks = (
        {"time": 1, "level": 1, "lev": 1, "plev": 1, "isobaricInhPa": 1}
        if red
        else None
    )
    ds = _read_paths(paths, decode_cf=False, chunks=chunks)
    ds = _apply_reduce(ds, red)
    ds = _normalize_grid(ds)
    ds = xr.decode_cf(ds)
    if red:
        ds = _materialize(ds, False)
    info["catalog"] = cat_path
    info["paths"] = paths
    ds.attrs.setdefault("nci_project", project)
    return ds, info


_CMIP6_ROOTS = ("/g/data/dk92/catalog/v2/esm",)
_CMIP6_PROJECT_ROOT = "/g/data/{project}/catalog/v2/esm"


def find_cmip6_catalog(project="oi10", catalog=None):
    """CMIP6 esm catalog: dk92-published collections first, then the project-local catalog service, rooted on the project id (oi10 publishes at /g/data/oi10/catalog/v2/esm/catalog.json, fs38 at /g/data/fs38/catalog/v2/esm/catalog.json -- so a non-oi10 project can never fall back to oi10's flat catalog)."""
    if catalog:
        return catalog
    roots = _CMIP6_ROOTS + (_CMIP6_PROJECT_ROOT.format(project=project),)
    for root in roots:
        try:
            return find_family_catalog(
                "cmip6", project, catalog=None, root=root
            )
        except ValueError:
            continue
    raise ValueError(
        f"no esm catalog found for cmip6-{project} "
        f"(tried roots: {list(roots)}); pass the catalog path via "
        "catalog=."
    )


def select_cmip6_rows(
    df,
    variables,
    experiment="historical",
    frequency="mon",
    ensemble="r1i1p1f1",
    model=None,
    prefer_models=("ACCESS-CM2", "ACCESS-ESM1-5", "ACCESS-CM1-0"),
    time=None,
):
    """CMIP6 flavour of :func:`select_cmip5_rows` (Amon table, r1i1p1f1 member, project_id = CMIP6, ACCESS models preferred)."""
    return select_cmip5_rows(
        df,
        variables,
        experiment=experiment,
        frequency=frequency,
        ensemble=ensemble,
        project="CMIP6",
        model=model,
        prefer_models=prefer_models,
        project_candidates=("CMIP6",),
        time=time,
    )


def load_cmip6_dataset(
    project="oi10",
    variables=("ua", "va", "ta", "hus"),
    experiment="historical",
    frequency="mon",
    ensemble="r1i1p1f1",
    model=None,
    ntime=6,
    grid_step=4,
    reduce=None,
    catalog=None,
    time=None,
):
    """Load a small, consistent CMIP6 slice merged into one Dataset."""
    cat_path = find_cmip6_catalog(project, catalog)
    df = _open(cat_path).df
    paths, info = select_cmip6_rows(
        df,
        variables,
        experiment=experiment,
        frequency=frequency,
        ensemble=ensemble,
        model=model,
        time=time,
    )
    red = (
        reduce
        if reduce is not None
        else {"time": ntime, "grid_step": grid_step}
    )
    chunks = (
        {"time": 1, "level": 1, "lev": 1, "plev": 1, "isobaricInhPa": 1}
        if red
        else None
    )
    ds = _merge_cmip6(_open_paths(paths, chunks))
    ds = _apply_reduce(ds, red)
    ds = _normalize_grid(ds)
    ds = xr.decode_cf(ds)
    if red:
        ds = _materialize(ds, False)
    info["catalog"] = cat_path
    info["paths"] = paths
    ds.attrs.setdefault("nci_project", project)
    return ds, info


def stack_levels(ds, spec):
    """Rebuild level axes from name-suffixed 2-D fields (level-in-name layout)."""
    out = ds
    for cls, s in (spec or {}).items():
        pat = re.compile(
            r"^(?P<stem>%s)(?P<lev>%s)$" % ("|".join(s["stems"]), s["suffix"])
        )
        groups = {}
        for name in list(out.data_vars):
            m = pat.match(name)
            if m is None:
                continue
            da = out[name]
            groups.setdefault(m["stem"], {}).setdefault(tuple(da.dims), {})[
                float(m["lev"])
            ] = name
        for stem, by_dims in groups.items():
            best_dims = max(by_dims, key=lambda d: (len(by_dims[d]), d))
            members = by_dims[best_dims]
            levels = sorted(members, reverse=True)
            das = [out[members[lv]] for lv in levels]
            ref = das[0]
            for other in das[1:]:
                for key in ("standard_name", "units"):
                    if ref.attrs.get(key) != other.attrs.get(key):
                        raise ValueError(
                            f"stack {stem!r}: {ref.name} and {other.name} "
                            f"disagree on {key!r} "
                            f"({ref.attrs.get(key)!r} vs {other.attrs.get(key)!r})"
                        )
            scalars = sorted(
                {c for da in das for c in da.coords if da[c].size == 1}
            )
            for c in sorted(set().union(*(set(da.coords) for da in das))):
                if c in scalars or not all(c in da.coords for da in das):
                    continue
                v0 = np.asarray(ref[c].values)
                if not all(
                    np.array_equal(v0, np.asarray(da[c].values))
                    for da in das[1:]
                ):
                    raise ValueError(
                        f"stack {stem!r}: {ref.name} and its level siblings "
                        f"disagree on shared coordinate {c!r}"
                    )
            das = [da.drop_vars(scalars, errors="ignore") for da in das]
            ref = das[0]
            out = out.drop_vars(scalars, errors="ignore")
            stacked = xr.concat(das, dim=s["coord"])
            coord_attrs = {"units": s["units"]}
            if s.get("coord_standard_name"):
                coord_attrs["standard_name"] = s["coord_standard_name"]
            coord_attrs["long_name"] = "pressure" if cls == "hpa" else cls
            lev_coord = xr.DataArray(
                np.asarray(levels, dtype=float),
                dims=(s["coord"],),
                attrs=coord_attrs,
            )
            stacked = stacked.assign_coords({s["coord"]: lev_coord})
            stacked.attrs = dict(ref.attrs)
            stacked = stacked.rename(stem)
            order = [
                d
                for d in ("time", s["coord"], "lat", "lon")
                if d in stacked.dims
            ]
            order += [d for d in stacked.dims if d not in order]
            stacked = stacked.transpose(*order)
            out = out.drop_vars([members[lv] for lv in levels])
            out[stem] = stacked
    return out


def select_consistent_rows(df, variable_regex, prefer_values=("AUST-04",)):
    """One row per variable name, from the largest facet-consistent group."""
    var_col = _facet_col(
        df, ("variable", "variables", "var", "variable_id", "var_id")
    )
    path_col = _facet_col(
        df, ("path", "file", "file_path", "uri", "file_url", "dataset_path")
    )
    if var_col is None or path_col is None:
        raise ValueError(
            f"catalog lacks variable/path columns (columns: {list(df.columns)})"
        )
    out = df[df[var_col].astype(str).str.match(variable_regex)]
    if out.empty:
        raise ValueError(f"no catalog rows match {variable_regex!r}")
    skip = {var_col, path_col, "time_range", "period", "version"}
    key_cols = [
        c
        for c in out.columns
        if c not in skip
        and 1 < out[c].nunique(dropna=False) < max(len(out), 3)
    ]
    sort_cols = [
        c for c in ("time_range", "period", "version") if c in out.columns
    ]

    def _row_key(row):
        return tuple(str(row[c]) for c in sort_cols)

    groups = {}
    for idx, row in out.iterrows():
        key = tuple(row[c] for c in key_cols)
        bucket = groups.setdefault(key, {})
        cur = bucket.get(row[var_col])
        if cur is None or _row_key(row) > _row_key(cur):
            bucket[row[var_col]] = row
    best_key, best = max(
        groups.items(),
        key=lambda kv: (
            len(kv[1]),
            any(any(str(v) == p for v in kv[0]) for p in prefer_values),
            tuple(sorted(str(k) for k in kv[0])),
        ),
    )
    info = dict(zip(key_cols, (str(k) for k in best_key)))
    info["n_variables"] = len(best)
    paths = [best[name][path_col] for name in sorted(best)]
    info["variables"] = sorted(best)
    return paths, info


def load_barra_dataset(
    family,
    project,
    stems=("ta", "ua", "va", "hus", "zg"),
    ntime=6,
    grid_step=4,
    reduce=None,
    catalog=None,
    freq=None,
    time=None,
):
    """Load a small, level-stacked slice of a level-in-name collection."""
    from xr_diag.canonical.loader import load_table

    table = load_table()
    fam = table.families.get(family)
    if fam is None or not fam.stack:
        raise ValueError(
            f"family {family!r} has no stack spec "
            f"(define it in xr_diag/canonical/families/{family}.yaml)"
        )
    spec = {cls: s.model_dump() for cls, s in fam.stack.items()}
    patterns = [
        r"^(?:%s)(?:%s)$" % ("|".join(stems), s["suffix"])
        for s in spec.values()
    ]
    regex = "|".join(patterns)
    cat_path = find_family_catalog(family, project, catalog)
    df = _open(cat_path).df
    if freq is not None:
        fcol = _facet_col(df, ("freq", "frequency"))
        if fcol is not None:
            df = df[df[fcol] == freq]
    if time is not None:
        if "start_time" in df.columns:
            st = df["start_time"].astype(str)
            en = df["end_time"].astype(str) if "end_time" in df.columns else st
            df = df[(st <= time) & (en >= time)]
        else:
            mask, tr_col = _time_covering_mask(df, time)
            if mask is None:
                raise ValueError(
                    "time= pin requested but the catalog has neither "
                    "start_time/end_time nor time_range/period/date_range "
                    f"columns (columns: {list(df.columns)})"
                )
            df = df[mask]
            if df.empty:
                raise ValueError(
                    f"no catalog rows of the stack cover time {time!r} "
                    f"(span column {tr_col!r})"
                )
    paths, info = select_consistent_rows(df, regex)
    red = (
        reduce
        if reduce is not None
        else {"time": ntime, "grid_step": grid_step}
    )
    chunks = (
        {"time": 1, "level": 1, "lev": 1, "plev": 1, "isobaricInhPa": 1}
        if red
        else None
    )
    ds = _read_paths(paths, decode_cf=False, chunks=chunks)
    ds = _apply_reduce(ds, red)
    ds = stack_levels(ds, spec)
    ds = _normalize_grid(ds)
    ds = xr.decode_cf(ds)
    if red:
        ds = _materialize(ds, False)
    info["catalog"] = cat_path
    info["paths"] = paths
    ds.attrs.setdefault("nci_project", project)
    return ds, info


def load_ccam_dataset(
    project="hq89",
    stems=("ta", "ua", "va", "hus", "zg"),
    ntime=6,
    grid_step=4,
    reduce=None,
    catalog=None,
    freq=None,
    time=None,
):
    """Load a small, level-stacked slice of the CCAM collection (hq89)."""
    return load_barra_dataset(
        "ccam",
        project,
        stems=stems,
        ntime=ntime,
        grid_step=grid_step,
        reduce=reduce,
        catalog=catalog,
        freq=freq,
        time=time,
    )
