"""Load + validate recipes.yaml into pydantic Recipe objects."""

import os
from typing import List

import yaml

from xr_diag.registry.schema import Recipe, RecipeTable


def _default_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "recipes.yaml")


def load_recipes(path: str = None) -> List[Recipe]:
    path = path or _default_path()
    with open(path, "r") as fh:
        raw = yaml.safe_load(fh)
    table = RecipeTable(**raw)
    return table.recipes


def recipes_by_id(path: str = None) -> dict:
    return {r.id: r for r in load_recipes(path)}
