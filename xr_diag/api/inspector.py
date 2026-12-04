"""DatasetInspector: public-facing entry point."""

import xarray as xr

from xr_diag.canonical.transforms import resolve_transform
from xr_diag.canonical.units import compatible as _units_compatible
from xr_diag.compute import validate
from xr_diag.compute.engine import DerivationEngine
from xr_diag.detection.cf_resolver import detect_roles, synthesize_air_pressure
from xr_diag.registry.loader import recipes_by_id
from xr_diag.plotting import renderer_mpl

_PLOT_SPECS = {
    "scalar_field": ("contourf", ["contourf", "contour", "pcolormesh"]),
    "vector_field": ("quiver", ["quiver", "barbs", "streamplot"]),
}

_RENDERERS = {"mpl": renderer_mpl}


def _get_renderer(backend):
    if backend in _RENDERERS:
        return _RENDERERS[backend]
    if backend == "earthkit":
        from xr_diag.plotting import renderer_earthkit

        _RENDERERS["earthkit"] = renderer_earthkit
        return _RENDERERS["earthkit"]
    if backend == "metpy":
        from xr_diag.plotting import renderer_metpy

        _RENDERERS["metpy"] = renderer_metpy
        return _RENDERERS["metpy"]
    raise ValueError(
        f"unknown plot backend: {backend!r} (use 'mpl', 'earthkit' or 'metpy')"
    )


def _units_of(arr):
    u = arr.attrs.get("units")
    if u is None:
        return None
    u = str(u)
    return u if u.strip() and u.strip().lower() != "none" else None


class DatasetInspector:
    def __init__(
        self, ds: xr.Dataset, recipes=None, project=None, strictness="all", bind=None
    ):
        self.ds = ds
        self.recipes = recipes if recipes is not None else recipes_by_id()
        self.engine = DerivationEngine(recipes)
        self.ambiguities = []
        self.bindings = detect_roles(
            ds, project=project, strictness=strictness, ambiguities=self.ambiguities
        )
        if bind:
            self._apply_explicit_bind(bind)
        self._raw_roles = None
        self._canonical_roles = None

    def _apply_explicit_bind(self, bind):
        """Explicit role bindings (the ladder's "bind explicitly" exit)."""
        from xr_diag.canonical.loader import load_table
        from xr_diag.canonical.schema import VariableBinding

        table = load_table()
        for role, name in dict(bind).items():
            spec = table.variables.get(role)
            self.bindings[role] = VariableBinding(
                role=role,
                variable=str(name),
                via="explicit",
                layer="explicit",
                dataset_family=(
                    self.bindings[role].dataset_family if role in self.bindings else None
                ),
                canonical_units=(spec.canonical_units if spec else None),
            )

    def detected_roles(self):
        """{role: source DataArray} as detected (no transform, no gate)."""
        if self._raw_roles is None:
            raw = {}
            for role, b in self.bindings.items():
                if b.via == "synthesis" or b.variable is None:
                    raw[role] = synthesize_air_pressure(self.ds)
                else:
                    raw[role] = self.ds[b.variable]
            self._raw_roles = raw
        return dict(self._raw_roles)

    def detect_roles(self):
        return self.detected_roles()

    def get_role_data(self, role):
        """Canonical materialisation of a bound role (lazy on dask inputs)."""
        if self._canonical_roles is not None and role in self._canonical_roles:
            return self._canonical_roles[role]
        b = self.bindings.get(role)
        if b is None:
            raise KeyError(f"role {role!r} is not bound in this dataset")
        if b.via == "synthesis" or b.variable is None:
            arr = synthesize_air_pressure(self.ds)
            if arr is None:
                raise KeyError(f"role {role!r}: pressure-level coordinate disappeared")
        else:
            arr = self.ds[b.variable]
        if b.units_hint and not _units_of(arr):
            arr = arr.assign_attrs({**arr.attrs, "units": b.units_hint})
        if b.transform:
            fn = resolve_transform(b.transform)
            if fn is None:
                raise ValueError(
                    f"role {role!r}: unknown transform {b.transform!r}"
                )
            arr = fn(arr)
        if b.canonical_units:
            u = _units_of(arr)
            if u is not None:
                accepted = validate.ROLE_UNITS.get(role) or [b.canonical_units]
                if not any(_units_compatible(u, a) for a in accepted):
                    raise ValueError(
                        f"role '{role}': units '{u}' are not compatible with "
                        f"{accepted}"
                    )
        if self._canonical_roles is None:
            self._canonical_roles = {}
        self._canonical_roles[role] = arr
        return arr

    def _canonical_map(self):
        if self._canonical_roles is None:
            self._canonical_roles = {
                role: self.get_role_data(role) for role in self.bindings
            }
        return self._canonical_roles

    def _role_for_source(self, name):
        """Reverse lookup: the single bound role whose source variable is ``name``."""
        matches = [role for role, b in self.bindings.items() if b.variable == name]
        if len(matches) > 1:
            raise ValueError(
                f"variable {name!r} is bound to multiple roles "
                f"({', '.join(sorted(matches))}); pass variable=<DataArray> "
                "to choose explicitly"
            )
        return matches[0] if matches else None

    def report(self):
        rep = self.engine.report(self.detected_roles(), self.ds)
        amb = {a["role"]: a for a in self.ambiguities}
        for info in rep.values():
            missing = info.get("missing") or ""
            if missing.startswith("missing role: "):
                role = missing.split(": ", 1)[1]
                if role in amb and role not in self.bindings:
                    a = amb[role]
                    names = ", ".join(c["variable"] for c in a["candidates"])
                    info["missing"] = (
                        f"ambiguous role: {role} ({len(a['candidates'])} candidates "
                        f"refused: {names}); bind explicitly to resolve"
                    )
        return rep

    def available_products(self):
        return self.engine.available_products(self.detected_roles(), self.ds)

    def product_info(self, recipe_id):
        return self.report().get(recipe_id)

    def validate_inputs(self, recipe_id):
        """Non-raising unit + range check of the required inputs."""
        recipe = self.recipes[recipe_id]
        issues = []
        for need in recipe.needs:
            role = need.role
            if role not in self.bindings:
                continue
            try:
                arr = self.get_role_data(role)
            except ValueError as ex:
                issues.append(str(ex))
                continue
            issues.extend(validate.check_role(role, arr))
        return issues

    def validate_output(self, recipe_id, out=None):
        """Non-raising physical-range check of a computed product."""
        recipe = self.recipes[recipe_id]
        if out is None:
            out = self.compute(recipe_id)
        return validate.check_output_range(recipe, out)

    def data_variables(self):
        """Data variable names that are time-resolved (selectable targets for the generic any-field products such as climatology/anomaly)."""
        names = []
        for v in self.ds.data_vars:
            if "time" in self.ds[v].dims:
                names.append(v)
        return names

    def generic_products(self):
        """Ids of the generic any-field products (need a chosen variable)."""
        return [
            rid
            for rid, r in self.recipes.items()
            if r.implemented and "variable" in r.optional_inputs
        ]

    def compute(self, recipe_id, variable=None, **kw):
        recipe = self.recipes[recipe_id]
        needs_var = "variable" in recipe.optional_inputs
        if needs_var and variable is None:
            raise ValueError(
                f"{recipe_id} needs a target variable; pass "
                f"variable=<name or DataArray> (e.g. one of {self.data_variables()})"
            )
        if variable is not None and not hasattr(variable, "dims"):
            role = self._role_for_source(variable)
            variable = (
                self.get_role_data(role) if role is not None else self.ds[variable]
            )
        extra = {} if variable is None else {"variable": variable}
        extra.update(kw)
        out = self.engine.compute(recipe_id, self._canonical_map(), **extra)
        return self._fill_horizontal(out)

    def _fill_horizontal(self, out):
        """Broadcast a low-dimensional result (e.g. f(lat)) onto the dataset's horizontal grid so map plots render as 2-D fields (lat, lon)."""
        pairs = (("lat", "latitude"), ("lon", "longitude"))
        for short, long in pairs:
            coord = None
            for name in (short, long):
                if name in self.ds.coords:
                    coord = self.ds[name]
                    break
            if coord is None or short in out.dims or short in out.coords:
                continue
            out = out.expand_dims({short: coord})
        order = [d for d in out.dims if d not in ("lat", "lon")] + [
            d for d in ("lat", "lon") if d in out.dims
        ]
        return out.transpose(*order)

    _SOUNDING_KEYS = {
        "air_temperature": "t",
        "specific_humidity": "q",
        "air_pressure": "p",
        "eastward_wind": "u",
        "northward_wind": "v",
    }

    def _sounding_view(self):
        """Dataset view with the sounding fields under the metpy renderer's keys (t/q/p/u/v), regardless of how the source named them — alias bindings (WRF-style 'T', 'Q', ...) are renamed, and the (possibly synthesised) air_pressure is materialised as the 'p' variable."""
        ren = {}
        for role, key in self._SOUNDING_KEYS.items():
            b = self.bindings.get(role)
            if b is None or b.variable is None or b.variable == key:
                continue
            if key in self.ds.variables:
                continue
            ren[b.variable] = key
        view = self.ds.rename(ren) if ren else self.ds
        if "p" not in view.variables and "air_pressure" in self.bindings:
            view = view.assign(p=self.get_role_data("air_pressure"))
        return view
    def plot_options(self, recipe_id):
        """Return the list of renderer kinds allowed for a recipe's products."""
        recipe = self.recipes[recipe_id]
        kinds = []
        for pk in recipe.plot_kinds:
            _, allowed = _PLOT_SPECS.get(pk, (None, ["contourf"]))
            kinds.extend(allowed)
        if not kinds and recipe.plot_type:
            base = {
                "contourf": "contourf",
                "pcolormesh": "pcolormesh",
                "contour": "contour",
                "quiver": "quiver",
                "barbs": "barbs",
                "streamplot": "streamplot",
                "line": "line",
            }.get(recipe.default_plot)
            kinds = [base] if base else []
        return kinds

    def plot(self, recipe_id, kind=None, backend="mpl", variable=None, **kwargs):
        recipe = self.recipes[recipe_id]
        if kind is None:
            kind = _PLOT_SPECS[recipe.plot_kinds[0]][0]
        renderer = _get_renderer(backend)
        data = self.compute(recipe_id, variable=variable)
        if backend == "metpy":
            kwargs.setdefault("dataset", self._sounding_view())
        return renderer.plot(data, kind=kind, title=recipe.produces.name, **kwargs)
