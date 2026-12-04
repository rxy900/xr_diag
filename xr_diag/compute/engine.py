"""DerivationEngine: dispatch recipe_id -> backend function, and report which products are computable given a detected role map."""

import importlib
import warnings

import xarray as xr

from xr_diag.compute import validate
from xr_diag.registry.loader import recipes_by_id


class DerivationEngine:
    def __init__(self, recipes=None):
        self.recipes = recipes if recipes is not None else recipes_by_id()

    def _callable(self, recipe):
        mod, fn = recipe.function.rsplit(".", 1)
        return getattr(importlib.import_module(mod), fn)

    @staticmethod
    def _vertical_dim(arr):
        """Return the name of a vertical/pressure dimension of arr, else None."""
        for d in arr.dims:
            if d not in ("time", "lat", "lon", "X", "Y", "x", "y"):
                return d
        return None

    def _need_satisfied(self, need, roles, dims):
        if need.role not in roles:
            return False, f"missing role: {need.role}"
        if need.dim and self._vertical_dim(roles[need.role]) is None:
            return (
                False,
                f"missing vertical dimension (got dims {list(roles[need.role].dims)})",
            )
        return True, None

    def check(self, recipe, roles, dims):
        """Return (satisfied: bool, missing_reason: str|None)."""
        for need in recipe.needs:
            ok, reason = self._need_satisfied(need, roles, dims)
            if not ok:
                return False, reason
        return True, None

    def report(self, roles, ds):
        """Map every recipe -> dict(status, missing) based on the dataset."""
        dims = set(ds.dims)
        out = {}
        for rid, recipe in self.recipes.items():
            if not recipe.implemented:
                out[rid] = {
                    "recipe": recipe,
                    "status": "planned",
                    "missing": "not yet implemented",
                }
                continue
            if "variable" in recipe.optional_inputs:
                out[rid] = {
                    "recipe": recipe,
                    "status": "needs_variable",
                    "missing": "select a target variable",
                }
                continue
            ok, reason = self.check(recipe, roles, dims)
            out[rid] = {
                "recipe": recipe,
                "status": "available" if ok else "needs_input",
                "missing": reason,
            }
        return out

    def available_products(self, roles, ds):
        return [
            rid
            for rid, info in self.report(roles, ds).items()
            if info["status"] == "available"
        ]

    def validate_inputs(self, recipe, role_map):
        """Unit + range check of required inputs; raises on a hard mismatch."""
        issues = validate.check_recipe(recipe, role_map)
        if issues:
            raise ValueError(
                f"input validation failed for recipe '{recipe.id}':\n"
                + "\n".join(issues)
            )

    def compute(self, recipe_id, role_map, **extra):
        recipe = self.recipes[recipe_id]
        if not recipe.implemented:
            raise NotImplementedError(
                f"recipe {recipe_id!r} is declared in the catalog but not yet "
                "implemented (no backend function)."
            )
        self.validate_inputs(recipe, role_map)
        kwargs = {}
        for need in recipe.needs:
            if need.role in role_map:
                kwargs[need.role] = role_map[need.role]
        for need in recipe.needs:
            if need.dim and need.role in role_map:
                kwargs["dim"] = self._vertical_dim(role_map[need.role])
        kwargs.update(extra)
        fn = self._callable(recipe)
        out = fn(**kwargs)
        for _meta in ("long_name", "standard_name"):
            out.attrs.pop(_meta, None)
        issues = validate.check_output_range(recipe, out)
        if issues:
            warnings.warn(
                "output range check failed:\n" + "\n".join(issues),
                RuntimeWarning,
                stacklevel=2,
            )
        return out
