"""Draft canonical-map entries for a new dataset collection."""

import xarray as xr
import yaml

from xr_diag.canonical.units import compatible, parse_units, same_unit

CF_TABLE_URL = (
    "https://cfconventions.org/Data/cf-standard-names/current/build/"
    "cf-standard-name-table.html"
)

ACTION_CF = "cf-resolved"
ACTION_MAPPED = "already-mapped"
ACTION_SUGGEST = "auto-suggest"
ACTION_REVIEW = "needs-review"
ACTION_UNMAPPED = "unmapped"


def harvest_dataset(ds):
    """Metadata records for every data variable of an open Dataset."""
    out = []
    for name in ds.data_vars:
        da = ds[name]
        out.append(
            {
                "name": str(name),
                "standard_name": da.attrs.get("standard_name") or None,
                "units": da.attrs.get("units") or None,
                "long_name": da.attrs.get("long_name", ""),
                "dims": list(da.dims),
                "shape": list(da.shape),
            }
        )
    return out


def _merge_records(records):
    merged = {}
    for rec in records:
        cur = merged.setdefault(rec["name"], dict(rec, n_files=0, mismatch=False))
        cur["n_files"] += 1
        if rec["units"] != cur["units"] or rec["standard_name"] != cur["standard_name"]:
            cur["mismatch"] = True
    return merged


def harvest_files(paths):
    """Harvest metadata from netCDF paths; failed opens are skipped."""
    records = []
    for path in paths:
        try:
            ds = xr.open_dataset(path)
        except Exception:
            continue
        try:
            records.extend(harvest_dataset(ds))
        finally:
            ds.close()
    return _merge_records(records)


def harvest_spark_index(path, sample=3):
    """Harvest variable metadata from an intake-spark parquet index."""
    import glob
    import os

    import pyarrow.compute as pc
    import pyarrow.dataset as pads
    import pyarrow.parquet as pq

    try:
        dataset = pads.dataset(path, unify_schemas=True)
    except Exception:
        dataset = pads.dataset(path)
    parts = (
        sorted(glob.glob(os.path.join(path, "part-*.parquet")))
        if os.path.isdir(path)
        else [path]
    )
    wanted = [f.name for f in dataset.schema.field("variables").type]

    per_var = {}
    for part in parts:
        col = (
            pq.ParquetFile(part)
            .read(columns=["variables"])
            .column("variables")
            .combine_chunks()
        )
        for name in wanted:
            recs = per_var.setdefault(name, [])
            if len(recs) >= sample:
                continue
            fa = col.field(name)
            payloads = (
                fa.filter(pc.is_valid(fa)).slice(0, sample - len(recs)).to_pylist()
            )
            for val in payloads:
                if not isinstance(val, dict):
                    continue
                attrs = val.get("attributes") or {}
                recs.append(
                    {
                        "name": name,
                        "standard_name": attrs.get("standard_name") or None,
                        "units": attrs.get("units") or None,
                        "long_name": attrs.get("long_name") or "",
                        "dims": list(val.get("dimensions") or []),
                        "shape": [],
                    }
                )
        del col
        if all(len(recs) >= sample for recs in per_var.values()):
            break
    return _merge_records([rec for recs in per_var.values() for rec in recs])


def catalog_groups(catalog_path, sample=3):
    """{variable: up to ``sample`` example paths} from an intake-esm catalog."""
    import intake_esm

    df = intake_esm.esm_datastore(catalog_path).df
    var_col = next(
        (c for c in ("variable", "variables", "var") if c in df.columns), None
    )
    path_col = next(
        (c for c in ("path", "file", "file_path", "uri") if c in df.columns), None
    )
    if var_col is None or path_col is None:
        raise ValueError(
            f"catalog lacks variable/path columns (columns: {list(df.columns)})"
        )
    if df[var_col].apply(lambda v: isinstance(v, (list, tuple))).any():
        df = df.explode(var_col)
    sampled = df.groupby(var_col)[path_col].apply(
        lambda s: list(s.unique()[: max(1, sample)])
    )
    return {str(var): paths for var, paths in sampled.items()}


def harvest_catalog(catalog_path, sample=3):
    """Harvest metadata from up to ``sample`` example files per catalog variable."""
    paths = []
    for plist in catalog_groups(catalog_path, sample).values():
        for p in plist:
            if p not in paths:
                paths.append(p)
    return harvest_files(paths)


def _cf_index(table):
    index = {}
    for role, spec in table.variables.items():
        if spec.cf_standard_name:
            index.setdefault(spec.cf_standard_name, []).append(role)
    return index


def _family_role(table, name, family):
    lowered = name.lower()
    if family:
        for role, spec in table.variables.items():
            if any(a.name.lower() == lowered for a in spec.aliases.get(family, [])):
                return role
    return None


def _fallback_roles(table, name):
    lowered = name.lower()
    return [
        role
        for role, spec in table.variables.items()
        if any(a.name.lower() == lowered for a in spec.fallback_aliases)
    ]


def _units_candidates(units, table):
    if not units:
        return []
    out = []
    for role, spec in table.variables.items():
        if spec.canonical_units is None:
            continue
        try:
            if compatible(units, spec.canonical_units):
                out.append(role)
        except ValueError:
            return []
    return out


def _verdict(rec, spec):
    if spec is None:
        return ""
    if spec.canonical_units is None:
        return "no-gate"
    units = rec.get("units")
    if not units:
        return "missing-units"
    try:
        if same_unit(units, spec.canonical_units):
            return "ok"
        if compatible(units, spec.canonical_units):
            return "convert"
        return "incompatible"
    except ValueError:
        return "unparseable"


def classify(records, table, family=None):
    """Classify harvested variables against the canonical table."""
    cf_index = _cf_index(table)
    results = []
    for name in sorted(records):
        rec = records[name]
        std = rec.get("standard_name")
        role = None
        candidates = []
        if std and std in cf_index:
            action, role, basis = ACTION_CF, cf_index[std][0], "cf"
        else:
            role = _family_role(table, name, family)
            if role is not None:
                action, basis = ACTION_MAPPED, "family-alias"
            else:
                fallback = _fallback_roles(table, name)
                if len(fallback) == 1:
                    action, role, basis = ACTION_SUGGEST, fallback[0], "fallback-name"
                elif len(fallback) > 1:
                    action, basis, candidates = ACTION_REVIEW, "fallback-name", fallback
                else:
                    cand = _units_candidates(rec.get("units"), table)
                    if cand:
                        action, basis, candidates = ACTION_REVIEW, "units", cand
                        if len(cand) == 1:
                            role = cand[0]
                    else:
                        action, basis = ACTION_UNMAPPED, "none"
        spec = table.variables.get(role) if role else None
        results.append(
            {
                "variable": name,
                "action": action,
                "role": role,
                "basis": basis,
                "candidates": candidates,
                "verdict": _verdict(rec, spec),
                "units": rec.get("units"),
                "standard_name": std,
                "mismatch": bool(rec.get("mismatch")),
            }
        )
    return results


def draft_yaml(results, table, project=None, family=None):
    """YAML text of the actionable additions, plus review comments."""
    lines = [
        "# canonical-map draft -- a per-family file. After reviewing the",
        "# needs-review / unmapped comments below, merge it into",
        "# xr_diag/canonical/families/<family>.yaml (or drop it in as an",
        "# $XR_DIAG_CANONICAL_MAP override; the merge is additive).",
    ]
    tree = {}
    if family:
        tree["family"] = family
        if project and table.projects.get(project) != family:
            tree["projects"] = [project]
    additions = {}
    for r in results:
        if r["action"] == ACTION_SUGGEST and r["role"] and family:
            additions.setdefault(r["role"], []).append(r["variable"])
    if additions:
        aliases = {}
        for role, names in additions.items():
            spec = table.variables.get(role)
            existing = [a.name for a in spec.aliases.get(family, [])] if spec else []
            aliases[role] = existing + [n for n in names if n not in existing]
        tree["aliases"] = aliases
    if tree:
        lines.append(
            yaml.safe_dump(tree, sort_keys=False, default_flow_style=None).rstrip("\n")
        )
    for r in results:
        if r["action"] == ACTION_REVIEW:
            lines.append(
                f"# needs-review: {r['variable']} (units {r['units']!r}, "
                f"standard_name {r['standard_name']!r}) -> candidates: "
                + ", ".join(r["candidates"])
            )
        elif r["action"] == ACTION_UNMAPPED:
            lines.append(
                f"# unmapped: {r['variable']} (units {r['units']!r}, "
                f"standard_name {r['standard_name']!r}) -> define a new role; "
                "prefer a CF Standard Name key from"
            )
            lines.append(f"#   {CF_TABLE_URL}")
        if r["mismatch"]:
            lines.append(
                f"# UNITS-MISMATCH across sampled files: {r['variable']} -- "
                "resolve before trusting any mapping"
            )
    return "\n".join(lines) + "\n"


def format_report(results, source="", family=None, project=None):
    """Human-readable per-variable classification table."""
    headers = ("action", "variable", "role", "basis", "verdict", "units")
    rows = []
    for r in results:
        role = r["role"] or ("|".join(r["candidates"]) if r["candidates"] else "-")
        rows.append(
            (
                r["action"],
                r["variable"],
                role,
                r["basis"],
                r["verdict"],
                str(r["units"]),
            )
        )
    width = [
        max(len(str(h)), *(len(row[i]) for row in rows)) if rows else len(h)
        for i, h in enumerate(headers)
    ]
    fmt = "  ".join(f"{{:<{w}}}" for w in width)
    out = [f"canonical-map suggestion report", f"  source : {source}"]
    if project:
        out.append(f"  project: {project} (family: {family})")
    elif family:
        out.append(f"  family : {family}")
    out.append("")
    out.append(fmt.format(*headers))
    out.append("  ".join("-" * w for w in width))
    for row in rows:
        out.append(fmt.format(*row))
    counts = {}
    for r in results:
        counts[r["action"]] = counts.get(r["action"], 0) + 1
    out.append("")
    out.append(
        "  "
        + ", ".join(f"{n} {a}" for a, n in sorted(counts.items()))
        + f"  (total {len(results)})"
    )
    mismatches = [r["variable"] for r in results if r["mismatch"]]
    if mismatches:
        out.append("  UNITS-MISMATCH across sampled files: " + ", ".join(mismatches))
    return "\n".join(out)


def format_form(records, source="", project=None, family=None):
    """Fill-in input form: harvested metadata plus the blank fields only a human can supply (temporal semantics, proposed role, known oddities)."""
    lines = ["canonical-map input form", f"  source : {source}"]
    if project:
        lines.append(f"  project: {project}")
    if family:
        lines.append(f"  family : {family}")
    lines.append("")
    for name in sorted(records):
        rec = records[name]
        lines.append(f"variable name   : {name}")
        lines.append(f"units           : {rec.get('units') or 'none'}")
        lines.append(f"standard_name   : {rec.get('standard_name') or 'none'}")
        lines.append(f"long_name       : {rec.get('long_name') or 'none'}")
        lines.append(f"dims            : {', '.join(rec.get('dims') or [])}")
        if rec.get("mismatch"):
            lines.append(
                "UNITS-MISMATCH  : attributes disagree across sampled files"
                " -- resolve before mapping"
            )
        lines.append(
            "temporal semantics (accumulated / per-interval / rate; blank if n/a):"
        )
        lines.append("proposed canonical role (CF standard name; blank if unsure):")
        lines.append("known oddities (mislabels, scaling, packing; blank if none):")
        lines.append("")
    return "\n".join(lines)
