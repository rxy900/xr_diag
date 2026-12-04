"""Resolve canonical roles from an xarray Dataset."""

import warnings

import cf_xarray  # noqa
import xarray as xr

from xr_diag.canonical.loader import load_table
from xr_diag.canonical.schema import AliasSpec, VariableBinding

_VERTICAL_DIMS = (
    "plev",
    "level",
    "lev",
    "isobaricInhPa",
    "height",
    "pressure_level",
    "sigma",
    "model_level_number",
)


def _has_vertical_dim(arr):
    return any(d in _VERTICAL_DIMS for d in arr.dims)


def _is_statistical_extreme(arr):
    cm = arr.attrs.get("cell_methods")
    cm = str(cm).lower() if cm else ""
    return "maximum" in cm or "minimum" in cm


def _ambiguous(role, cands, why, refusals=None):
    names = sorted(str(c.name) for c in cands)
    shown = ", ".join(names[:6]) + (
        f" ...+{len(names) - 6} more" if len(names) > 6 else ""
    )
    warnings.warn(
        f"role {role!r}: {len(cands)} CF standard_name match(es) ({shown}) -- "
        f"{why}; refusing to bind rather than guessing. Load a single "
        "placement, stack level-suffixed fields onto a level axis, or bind "
        "explicitly.",
        stacklevel=3,
    )
    if refusals is not None:
        refusals.append(
            {
                "role": role,
                "reason": why,
                "candidates": [
                    {
                        "variable": str(c.name),
                        "dims": [str(d) for d in c.dims],
                        "units": (
                            str(c.attrs["units"]) if c.attrs.get("units") else None
                        ),
                    }
                    for c in cands
                ],
            }
        )
    return None


def _refuses_extreme(role, cand, refusals=None):
    return _ambiguous(
        role,
        [cand],
        "is a statistical maximum/minimum (cell_methods) and belongs to an "
        "extension role, not the plain role",
        refusals,
    )


def _pick_among_candidates(role, cands, refusals=None):
    """Deterministic, evidence-based choice among multiple CF matches."""
    if role in _COORD_ROLES:
        dimc = [c for c in cands if c.ndim == 1 and c.name in c.dims]
        if len(dimc) == 1:
            return dimc[0]
        return _ambiguous(role, cands, "no unique dimension coordinate", refusals)
    plain = [c for c in cands if not _is_statistical_extreme(c)]
    if not plain:
        return _ambiguous(
            role, cands, "all matches are statistical maxima/minima", refusals
        )
    columns = [c for c in plain if _has_vertical_dim(c)]
    if len(columns) == 1:
        return columns[0]
    if len(columns) > 1:
        return _ambiguous(role, cands, "multiple column-shaped matches", refusals)
    if len(plain) == 1:
        return plain[0]
    return _ambiguous(role, cands, "indistinguishable same-shape matches", refusals)


def _resolve_cf(ds: xr.Dataset, role: str, refusals=None):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*not found in object but are referred to in the CF attributes.*",
        )
        try:
            arr = ds.cf[role]
        except KeyError:
            pass
        except Exception:
            return None
        else:
            if role not in _COORD_ROLES and _is_statistical_extreme(arr):
                return _refuses_extreme(role, arr, refusals)
            return arr
        try:
            matches = ds.cf[[role]]
        except Exception:
            return None
    cands = [ds[name] for name in sorted(matches.data_vars) if name in ds.data_vars]
    if not cands:
        return None
    if len(cands) == 1:
        if role not in _COORD_ROLES and _is_statistical_extreme(cands[0]):
            return _refuses_extreme(role, cands[0], refusals)
        return cands[0]
    return _pick_among_candidates(role, cands, refusals)


_PRESSURE_COORDS = ("isobaricInhPa", "plev", "level", "pressure_level", "lev")

_HPA_UNITS = {
    "hpa",
    "hectopascal",
    "hectopascals",
    "millibar",
    "millibars",
    "mb",
    "mbar",
}
_PA_UNITS = {"pa", "pascal", "pascals"}


def _pressure_coord(ds: xr.Dataset):
    """Return (dim, DataArray) for a pressure-level coordinate, else None."""
    for cname in _PRESSURE_COORDS:
        if cname not in ds.coords:
            continue
        coord = ds[cname]
        if coord.size == 0:
            continue
        vals = coord.values.ravel()
        try:
            mn, mx = float(vals.min()), float(vals.max())
        except (TypeError, ValueError):
            continue
        u_attr = coord.attrs.get("units")
        u = str(u_attr).strip().lower() if u_attr else ""
        if u and u not in _HPA_UNITS and u not in _PA_UNITS:
            continue
        scale = 100.0 if u in _PA_UNITS else 1.0
        if 0.5 <= mn / scale and mx / scale <= 1150.0 and mn < mx:
            dim = coord.dims[0]
            return dim, coord
    return None


def synthesize_air_pressure(ds: xr.Dataset):
    """The synthesised air_pressure DataArray for ``ds``, or None."""
    pc = _pressure_coord(ds)
    if pc is None:
        return None
    dim, coord = pc
    arr = xr.DataArray(coord.values, dims=(dim,), coords={dim: coord})
    arr.attrs["units"] = coord.attrs.get("units") or "hPa"
    return arr


_COORD_ROLES = {"latitude", "longitude"}


def _match_names(ds: xr.Dataset, role: str, aliases):
    """Ordered alias-name match (AliasSpec list) -> (name, AliasSpec) | None."""
    pools = [ds.coords, ds.data_vars] if role in _COORD_ROLES else [ds.data_vars]
    names = [a.name if isinstance(a, AliasSpec) else str(a) for a in aliases]
    for pool in pools:
        for nm in names:
            if nm in pool:
                return nm
    for pool in pools:
        lowered = {str(k).lower(): k for k in pool}
        for nm in names:
            hit = lowered.get(nm.lower())
            if hit is not None:
                return hit
    return None


def _binding(role, spec, arr, via, layer, family, alias=None):
    return VariableBinding(
        role=role,
        variable=getattr(arr, "name", None),
        via=via,
        layer=layer,
        dataset_family=family,
        source_units=(str(arr.attrs.get("units")) if arr.attrs.get("units") else None),
        units_hint=(alias.units_hint if alias else None),
        transform=(alias.transform if alias else None),
        canonical_units=spec.canonical_units,
    )


def detect_roles(
    ds: xr.Dataset, project=None, strictness="all", ambiguities=None
) -> dict:
    """Return ``{role: VariableBinding}`` for every canonical role present."""
    table = load_table()
    proj = project if project is not None else ds.attrs.get("nci_project")
    family = table.projects.get(str(proj)) if proj else None
    if strictness not in ("all", "curated", "cf"):
        raise ValueError(f"unknown strictness {strictness!r}")

    refusals = [] if ambiguities is None else ambiguities
    bindings = {}
    for role, spec in table.variables.items():
        arr = _resolve_cf(ds, role, refusals)
        if arr is not None:
            bindings[role] = _binding(role, spec, arr, "cf", "cf", family)
            continue
        if strictness == "cf":
            continue
        if family is not None and family in spec.aliases:
            hit = _match_names(ds, role, spec.aliases[family])
            if hit is not None:
                alias = next(
                    a for a in spec.aliases[family] if a.name.lower() == hit.lower()
                )
                arr = ds[hit]
                bindings[role] = _binding(
                    role, spec, arr, "alias", f"family:{family}", family, alias
                )
                continue
        if strictness == "curated":
            continue
        hit = _match_names(ds, role, spec.fallback_aliases)
        if hit is not None:
            alias = next(
                a for a in spec.fallback_aliases if a.name.lower() == hit.lower()
            )
            arr = ds[hit]
            bindings[role] = _binding(
                role, spec, arr, "fallback", "package:roles.yaml", family, alias
            )
            continue
        if role == "air_pressure":
            arr = synthesize_air_pressure(ds)
            if arr is not None:
                bindings[role] = _binding(
                    role, spec, arr, "synthesis", "synthesis", family
                )
    return bindings
