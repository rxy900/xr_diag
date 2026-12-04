"""Pydantic models for the canonical variable map."""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from xr_diag.canonical.transforms import resolve_transform
from xr_diag.canonical.units import parse_units


class AliasSpec(BaseModel):
    """One candidate variable name, with optional normalisation hooks."""

    name: str
    transform: Optional[str] = None
    units_hint: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_str(cls, v):
        if isinstance(v, str):
            return {"name": v}
        return v


class VariableSpec(BaseModel):
    cf_standard_name: Optional[str] = None
    canonical_units: Optional[str] = None
    aliases: Dict[str, List[AliasSpec]] = Field(default_factory=dict)
    fallback_aliases: List[AliasSpec] = Field(default_factory=list)
    description: str = ""

    @field_validator("canonical_units")
    @classmethod
    def _parseable_units(cls, v):
        if v is not None:
            parse_units(v)
        return v


class StackSpec(BaseModel):
    """One level-stacking rule for a family: name-suffixed 2-D fields (``ta850``-style per-level layouts) are rebuilt onto a level axis."""

    stems: List[str]
    suffix: str
    coord: str
    units: str
    coord_standard_name: Optional[str] = None

    @field_validator("units")
    @classmethod
    def _parseable_units(cls, v):
        parse_units(v)
        return v


class FamilySpec(BaseModel):
    """One dataset family file (families/<family>.yaml)."""

    family: Optional[str] = None
    projects: List[str] = Field(default_factory=list)
    aliases: Dict[str, List[AliasSpec]] = Field(default_factory=dict)
    stack: Dict[str, StackSpec] = Field(default_factory=dict)
    description: str = ""


class CanonicalTable(BaseModel):
    projects: Dict[str, str] = Field(default_factory=dict)
    variables: Dict[str, VariableSpec] = Field(default_factory=dict)
    families: Dict[str, FamilySpec] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _resolvable_transforms(self):
        for role, spec in self.variables.items():
            families = list(spec.aliases.values()) + [spec.fallback_aliases]
            for aliases in families:
                for alias in aliases:
                    if alias.transform and resolve_transform(alias.transform) is None:
                        raise ValueError(
                            f"role {role!r} alias {alias.name!r}: "
                            f"unknown transform {alias.transform!r}"
                        )
        return self


class VariableBinding(BaseModel):
    """Metadata-only detection result: WHERE a role comes from and HOW to materialise it."""

    role: str
    variable: Optional[str] = None
    via: str
    layer: str = "package"
    dataset_family: Optional[str] = None
    source_units: Optional[str] = None
    units_hint: Optional[str] = None
    transform: Optional[str] = None
    canonical_units: Optional[str] = None
