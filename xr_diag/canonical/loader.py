"""Layered loading of the canonical variable map."""

import glob
import os
from functools import lru_cache

import yaml

from xr_diag.canonical.schema import CanonicalTable, FamilySpec

_ENV = "XR_DIAG_CANONICAL_MAP"
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def default_path():
    """The package base directory (roles.yaml + families/*.yaml)."""
    return _PKG_DIR


def _entry_name(entry):
    if isinstance(entry, dict):
        return str(entry.get("name", "")).lower()
    if isinstance(entry, str):
        return entry.lower()
    return str(getattr(entry, "name", "")).lower()


def _merge_lists(front, back):
    seen = {_entry_name(e) for e in front}
    return list(front) + [e for e in back if _entry_name(e) not in seen]


def _merge(base, override):
    projects = dict(base.get("projects") or {})
    projects.update(override.get("projects") or {})

    variables = dict(base.get("variables") or {})
    for role, spec in (override.get("variables") or {}).items():
        if role not in variables:
            variables[role] = spec
            continue
        cur = variables[role]
        for key in ("cf_standard_name", "canonical_units", "description"):
            if spec.get(key) is not None:
                cur[key] = spec[key]
        for family, names in (spec.get("aliases") or {}).items():
            existing = (cur.get("aliases") or {}).get(family, [])
            cur.setdefault("aliases", {})[family] = _merge_lists(names, existing)
        fallback = spec.get("fallback_aliases") or []
        if fallback:
            cur["fallback_aliases"] = _merge_lists(
                fallback, cur.get("fallback_aliases") or []
            )

    families = dict(base.get("families") or {})
    for family, spec in (override.get("families") or {}).items():
        families.setdefault(family, spec)

    return {
        "projects": projects,
        "variables": variables,
        "families": families,
    }


def _read_raw(path):
    with open(path, "r") as fh:
        return yaml.safe_load(fh) or {}


def _is_family_file(raw):
    return "family" in raw or ("aliases" in raw and "variables" not in raw)


def _family_layer(raw, path, known_roles):
    """Convert a family file {family, projects, aliases, stack} to merge format."""
    spec = FamilySpec(**raw)
    if not spec.family:
        raise ValueError(f"family file {path!r} has no 'family' key")
    unknown = [r for r in spec.aliases if r not in known_roles]
    if unknown:
        raise ValueError(
            f"family file {path!r} (family {spec.family!r}) aliases unknown "
            f"role(s) {unknown} -- roles are defined in roles.yaml"
        )
    return {
        "projects": {p: spec.family for p in spec.projects},
        "variables": {
            role: {"aliases": {spec.family: names}}
            for role, names in spec.aliases.items()
        },
        "families": {spec.family: spec.model_dump()},
    }


def _layer(base, path):
    """Merge one override layer (file in either format, or a directory)."""
    if os.path.isdir(path):
        roles = os.path.join(path, "roles.yaml")
        if os.path.exists(roles):
            base = _merge(base, _read_raw(roles))
        for fam in sorted(glob.glob(os.path.join(path, "families", "*.yaml"))):
            base = _merge(
                base,
                _family_layer(_read_raw(fam), fam, set(base.get("variables") or {})),
            )
        return base
    raw = _read_raw(path)
    if _is_family_file(raw):
        return _merge(base, _family_layer(raw, path, set(base.get("variables") or {})))
    return _merge(base, raw)


def _package_base():
    base = _read_raw(os.path.join(_PKG_DIR, "roles.yaml"))
    for fam in sorted(glob.glob(os.path.join(_PKG_DIR, "families", "*.yaml"))):
        base = _merge(
            base, _family_layer(_read_raw(fam), fam, set(base.get("variables") or {}))
        )
    return base


@lru_cache(maxsize=8)
def _merged(override_path):
    raw = _package_base()
    if override_path:
        raw = _layer(raw, override_path)
    return CanonicalTable(**raw)


def load_table(path=None):
    """Load the canonical table: package base merged with an override layer."""
    override = path or os.environ.get(_ENV)
    return _merged(os.path.abspath(override) if override else None)
