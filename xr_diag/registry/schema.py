"""Pydantic models for Recipe / NeedSpec / ProducesSpec."""

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class NeedSpec(BaseModel):
    role: str
    dim: Optional[str] = None


class ProducesSpec(BaseModel):
    name: str
    units: str = ""


class Backend(str, Enum):
    metpy = "metpy"
    custom = "custom"


class Recipe(BaseModel):
    id: str
    category: str = "General"
    needs: List[NeedSpec] = Field(default_factory=list)
    produces: ProducesSpec
    backend: str = ""
    function: str = ""
    plot_kinds: List[str] = Field(default_factory=list)

    plot_type: str = ""
    default_plot: str = ""
    alternative_plots: List[str] = Field(default_factory=list)
    optional_inputs: List[str] = Field(default_factory=list)
    required_dimensions: List[str] = Field(default_factory=list)
    formula: str = ""
    implemented: bool = True
    valid_range: Optional[List[float]] = None

    @field_validator("function")
    @classmethod
    def _check_plugin_format(cls, v):
        if v and "." not in v:
            raise ValueError(f"function must be module.Callable (got {v!r})")
        return v

    @field_validator("valid_range")
    @classmethod
    def _check_valid_range(cls, v):
        if v is not None and (len(v) != 2 or v[0] >= v[1]):
            raise ValueError(f"valid_range must be [lo, hi] with lo < hi (got {v!r})")
        return v


class RecipeTable(BaseModel):
    recipes: List[Recipe]
