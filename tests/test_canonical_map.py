"""Tests for the canonical variable map (xr_diag.canonical)."""

import os
import subprocess
import sys

import numpy as np
import pytest
import xarray as xr
import yaml

from xr_diag.canonical import suggest
from xr_diag.canonical.loader import default_path, load_table
from xr_diag.canonical.schema import AliasSpec, CanonicalTable, VariableSpec
from xr_diag.canonical.transforms import (
    era5_tp_deaccumulate,
    resolve_transform,
    wrf_theta_perturbation,
)
from xr_diag.canonical.units import compatible, parse_units, same_unit

SCRIPT = os.path.join(
    os.path.dirname(__file__), "..", "scripts", "suggest_map.py"
)

CF_PINNED_NAMES = {
    "eastward_wind",
    "northward_wind",
    "air_temperature",
    "specific_humidity",
    "air_pressure",
    "latitude",
    "longitude",
    "geopotential",
    "geopotential_height",
    "eastward_sea_water_velocity",
    "northward_sea_water_velocity",
}


def test_package_table_loads():
    table = load_table()
    assert table.projects["wb00"] == "weatherbench"
    assert table.projects["rt52"] == "era5"
    assert "air_temperature" in table.variables
    temp = table.variables["air_temperature"]
    assert [a.name for a in temp.aliases["era5"]] == ["t", "t2m"]
    assert [a.name for a in temp.fallback_aliases][:2] == ["t", "t2m"]
    precip = table.variables["precipitation"]
    tp = precip.aliases["weatherbench"][0]
    assert (tp.name, tp.transform, tp.units_hint) == (
        "tp",
        "wb00_tp_amount",
        "m",
    )
    tp5 = precip.aliases["era5"][0]
    assert (tp5.name, tp5.transform) == ("tp", "era5_tp_deaccumulate")


def test_cf_names_match_the_standard_name_table():
    table = load_table()
    claimed = {
        spec.cf_standard_name
        for spec in table.variables.values()
        if spec.cf_standard_name
    }
    assert claimed == CF_PINNED_NAMES


def test_every_recipe_role_has_a_map_entry():
    from xr_diag.registry.loader import load_recipes

    table = load_table()
    roles = {need.role for recipe in load_recipes() for need in recipe.needs}
    missing = roles - set(table.variables)
    assert not missing, (
        f"recipe roles missing from the canonical map: {missing}"
    )


def test_recipe_roles_have_candidates():
    from xr_diag.registry.loader import load_recipes

    table = load_table()
    roles = {need.role for recipe in load_recipes() for need in recipe.needs}
    for role in sorted(roles):
        spec = table.variables[role]
        assert spec.aliases or spec.fallback_aliases, (
            f"role {role} is referenced by recipes but has no source candidate"
        )


def test_cmip_families_seeded():
    table = load_table()
    temp = [
        a.name for a in table.variables["air_temperature"].aliases["cmip6"]
    ]
    assert temp == ["ta", "tas"]
    geo_height = [
        a.name for a in table.variables["geopotential_height"].aliases["cmip5"]
    ]
    assert geo_height == ["zg"]
    assert [
        a.name for a in table.variables["geopotential_height"].aliases["ccam"]
    ] == ["zg"]
    for fam in ("cmip5", "cmip6", "barra2", "barpa", "ccam"):
        entry = table.variables["geopotential"].aliases[fam][0]
        assert entry.name == "zg"
        assert entry.transform == "zg_to_geopotential"
        assert entry.units_hint == "m"
    assert table.projects["oi10"] == "cmip6"
    assert table.projects["fs38"] == "cmip6"
    assert table.projects["rr3"] == "cmip5"
    assert table.projects["al33"] == "cmip5"
    assert "pr" not in [
        a.name
        for a in table.variables["precipitation"].aliases.get("cmip6", [])
    ]


def test_cmip5_driver_script_requires_a_source():
    script = os.path.join(
        os.path.dirname(__file__), "..", "scripts", "suggest_map_cmip5.py"
    )
    proc = subprocess.run(
        [sys.executable, script], capture_output=True, text=True
    )
    assert proc.returncode != 0


def test_family_files_split_per_dataset():
    """The package base is roles.yaml + one file per family: every family's aliases live in its own file, so maintaining a dataset touches only that file."""
    import glob

    from xr_diag.canonical import loader as loader_mod

    pkg = os.path.dirname(os.path.abspath(loader_mod.__file__))
    fam_files = sorted(
        os.path.basename(p)[:-5]
        for p in glob.glob(os.path.join(pkg, "families", "*.yaml"))
    )
    assert fam_files == [
        "barpa",
        "barra2",
        "ccam",
        "cmip5",
        "cmip6",
        "era5",
        "weatherbench",
    ]
    table = load_table()
    assert table.projects == {
        "wb00": "weatherbench",
        "rt52": "era5",
        "oi10": "cmip6",
        "fs38": "cmip6",
        "rr3": "cmip5",
        "al33": "cmip5",
        "hq89": "ccam",
        "ob53": "barra2",
        "py18": "barpa",
    }
    roles_raw = yaml.safe_load(open(os.path.join(pkg, "roles.yaml")))
    for spec in roles_raw["variables"].values():
        assert not spec.get("aliases"), "family aliases must live in families/"


def test_merge_is_idempotent():
    base = load_table()
    merged = load_table(path=default_path())
    assert merged.projects == base.projects
    assert set(merged.variables) == set(base.variables)
    for role, spec in base.variables.items():
        other = merged.variables[role]
        assert {f: [a.name for a in v] for f, v in spec.aliases.items()} == {
            f: [a.name for a in v] for f, v in other.aliases.items()
        }
        assert [a.name for a in spec.fallback_aliases] == [
            a.name for a in other.fallback_aliases
        ]


def test_string_alias_coercion():
    spec = VariableSpec(
        canonical_units="K",
        aliases={
            "era5": ["t", {"name": "tp", "transform": "era5_tp_deaccumulate"}]
        },
    )
    assert spec.aliases["era5"][0] == AliasSpec(name="t")
    assert spec.aliases["era5"][1].units_hint is None


def test_wb00_tp_amount_is_per_step_not_deaccumulated():
    """wb00 tp is empirically per-step hourly totals in metres: the transform must convert units and clip negative noise, NOT difference (differencing per-step totals produced ~50 % negative amounts on real data)."""
    import xarray as xr

    from xr_diag.canonical.transforms import wb00_tp_amount

    da = xr.DataArray(
        np.array([[0.001, -1.9e-9], [0.002, 0.004]]),
        dims=("time", "loc"),
        attrs={"units": "m"},
    )
    out = wb00_tp_amount(da)
    np.testing.assert_allclose(out.values, [[1.0, 0.0], [2.0, 4.0]])
    assert out.attrs["units"] == "mm"
    same = wb00_tp_amount(
        xr.DataArray(np.array([0.001, 0.001]), dims=("time",))
    )
    np.testing.assert_allclose(same.values, [1.0, 1.0])


def test_unknown_transform_rejected():
    with pytest.raises(Exception) as err:
        CanonicalTable(
            projects={"xx00": "fam"},
            variables={
                "air_temperature": {
                    "canonical_units": "K",
                    "aliases": {
                        "fam": [{"name": "tt", "transform": "no_such_thing"}]
                    },
                }
            },
        )
    msg = str(err.value)
    assert "air_temperature" in msg and "tt" in msg and "no_such_thing" in msg


def test_dotted_path_transform_accepted():
    table = CanonicalTable(
        variables={
            "air_temperature": {
                "canonical_units": "K",
                "aliases": {
                    "fam": [
                        {
                            "name": "tt",
                            "transform": "xr_diag.canonical.transforms.wrf_theta_perturbation",
                        }
                    ]
                },
            }
        }
    )
    assert table.variables["air_temperature"].aliases["fam"][0].name == "tt"
    assert (
        resolve_transform("xr_diag.canonical.transforms.era5_tp_deaccumulate")
        is not None
    )
    assert resolve_transform("not.a.real.path") is None
    assert resolve_transform("unknown_builtin") is None


def test_unparseable_canonical_units_rejected():
    with pytest.raises(Exception):
        VariableSpec(canonical_units="banana")


def test_parse_units_cf_forms():
    assert parse_units("m s-1") == parse_units("m/s")
    assert parse_units("m2 s-2") == parse_units("m**2 s**-2")
    assert parse_units("kg kg-1") == parse_units("1")
    assert parse_units("millibars") == parse_units("millibar")
    assert same_unit("hPa", "millibar")


def test_parse_units_rejects_unknown():
    for bad in ("degrees_north", "m of water equivalent", "banana"):
        with pytest.raises(ValueError):
            parse_units(bad)


def test_compatible_gate():
    assert compatible("degC", "K")
    assert compatible("g kg-1", "kg kg-1")
    assert compatible("hPa", "Pa")
    assert not compatible("m", "m2 s-2")
    assert not compatible("m s-1", "K")


def test_same_unit_identity():
    assert same_unit("m s-1", "m/s")
    assert same_unit("K", "degK")
    assert not same_unit("hPa", "Pa")
    assert not same_unit("degC", "K")
    assert not same_unit("%", "1")


def test_era5_tp_deaccumulate_values_and_units():
    da = xr.DataArray(
        np.array([0.001, 0.002, 0.005]),
        dims="time",
        attrs={"units": "m", "long_name": "total precipitation"},
    )
    out = era5_tp_deaccumulate(da)
    assert out.attrs["units"] == "kg m-2"
    assert out.attrs["long_name"] == "total precipitation"
    values = out.values
    assert np.isnan(values[0])
    assert np.allclose(values[1:], [1.0, 3.0])


def test_wrf_theta_perturbation_values_and_units():
    da = xr.DataArray(np.array([-10.0, 0.0]), dims="x", attrs={"units": "K"})
    out = wrf_theta_perturbation(da)
    assert np.allclose(out.values, [290.0, 300.0])
    assert out.attrs["units"] == "K"


def test_transforms_stay_lazy():
    da = xr.DataArray(np.array([0.001, 0.002, 0.005]), dims="time").chunk(1)
    out = era5_tp_deaccumulate(da)
    assert out.chunks is not None
    theta = wrf_theta_perturbation(da)
    assert theta.chunks is not None


def _override_file(tmp_path, text):
    path = tmp_path / "override.yaml"
    path.write_text(text)
    return str(path)


def test_override_prepends_and_adds(tmp_path):
    override = _override_file(
        tmp_path,
        """
projects:
  xx00: newfam
variables:
  air_temperature:
    aliases:
      era5: [TK]
  omega:
    cf_standard_name: null
    canonical_units: s-1
    fallback_aliases: [omg]
""",
    )
    table = load_table(path=override)
    assert table.projects["xx00"] == "newfam"
    assert table.projects["rt52"] == "era5"
    era5_temp = [
        a.name for a in table.variables["air_temperature"].aliases["era5"]
    ]
    assert era5_temp == ["TK", "t", "t2m"]
    assert "omega" in table.variables
    base = load_table()
    assert "omega" not in base.variables


def test_env_var_layer(tmp_path, monkeypatch):
    override = _override_file(
        tmp_path,
        "variables:\n  omega:\n    fallback_aliases: [omg]\n",
    )
    monkeypatch.setenv("XR_DIAG_CANONICAL_MAP", override)
    assert "omega" in load_table().variables
    monkeypatch.delenv("XR_DIAG_CANONICAL_MAP")
    assert "omega" not in load_table().variables


def test_override_dedups(tmp_path):
    override = _override_file(
        tmp_path,
        "variables:\n  air_temperature:\n    fallback_aliases: [tas, temp]\n",
    )
    table = load_table(path=override)
    names = [
        a.name for a in table.variables["air_temperature"].fallback_aliases
    ]
    assert names == ["tas", "temp", "t", "t2m", "t2", "air"]


def test_family_file_override_adds_new_dataset(tmp_path):
    """The drop-in path for a new dataset: ONE family file, additive, no other family touched."""
    fam = _override_file(
        tmp_path,
        """
family: newfam
projects: [xx00]
aliases:
  air_temperature: [tt]
  specific_humidity: [{name: qq, units_hint: kg kg-1}]
""",
    )
    table = load_table(path=fam)
    assert table.projects["xx00"] == "newfam"
    assert [
        a.name for a in table.variables["air_temperature"].aliases["newfam"]
    ] == ["tt"]
    qq = table.variables["specific_humidity"].aliases["newfam"][0]
    assert (qq.name, qq.units_hint) == ("qq", "kg kg-1")
    base = load_table()
    assert set(base.projects) | {"xx00"} == set(table.projects)
    for role, spec in base.variables.items():
        assert spec.aliases.keys() <= table.variables[role].aliases.keys()


def test_family_file_override_prepends_to_existing_family(tmp_path):
    fam = _override_file(
        tmp_path,
        "family: era5\nprojects: [zz99]\naliases:\n  air_temperature: [TK]\n",
    )
    table = load_table(path=fam)
    assert table.projects["zz99"] == "era5"
    assert [
        a.name for a in table.variables["air_temperature"].aliases["era5"]
    ] == [
        "TK",
        "t",
        "t2m",
    ]


def test_family_file_unknown_role_rejected(tmp_path):
    fam = _override_file(
        tmp_path,
        "family: newfam\nprojects: [xx00]\naliases:\n  not_a_role: [tt]\n",
    )
    with pytest.raises(ValueError, match="not_a_role"):
        load_table(path=fam)


def test_env_dir_layer(tmp_path, monkeypatch):
    """$XR_DIAG_CANONICAL_MAP may point at a whole package-style directory."""
    fams = tmp_path / "families"
    fams.mkdir()
    (fams / "newfam.yaml").write_text(
        "family: newfam\nprojects: [xx00]\naliases:\n  air_temperature: [tt]\n"
    )
    monkeypatch.setenv("XR_DIAG_CANONICAL_MAP", str(tmp_path))
    table = load_table()
    assert table.projects["xx00"] == "newfam"
    assert table.projects["rt52"] == "era5"
    monkeypatch.delenv("XR_DIAG_CANONICAL_MAP")
    assert "xx00" not in load_table().projects


def _records(*specs):
    records = {}
    for name, attrs in specs:
        ds = xr.Dataset({name: (("x",), np.zeros(2), attrs)})
        for rec in suggest.harvest_dataset(ds):
            records[rec["name"]] = rec
    return records


def test_classify_all_tiers():
    table = load_table()
    records = _records(
        ("t2m", {"units": "K"}),
        ("tas", {"units": "K"}),
        ("hus", {"units": "1"}),
        ("weird_temp", {"standard_name": "air_temperature", "units": "K"}),
        ("my_temp", {"units": "degC"}),
        ("energy_flux", {"units": "W m-2"}),
        ("rotational", {"units": "J kg-1"}),
    )
    by_var = {
        r["variable"]: r
        for r in suggest.classify(records, table, family="era5")
    }

    assert by_var["t2m"]["action"] == suggest.ACTION_MAPPED
    assert by_var["t2m"]["role"] == "air_temperature"
    assert by_var["t2m"]["verdict"] == "ok"

    assert by_var["tas"]["action"] == suggest.ACTION_REVIEW
    assert by_var["tas"]["basis"] == "fallback-name"
    assert set(by_var["tas"]["candidates"]) == {
        "air_temperature",
        "surface_air_temperature",
    }

    assert by_var["hus"]["action"] == suggest.ACTION_SUGGEST
    assert by_var["hus"]["role"] == "specific_humidity"

    assert by_var["weird_temp"]["action"] == suggest.ACTION_CF
    assert by_var["weird_temp"]["basis"] == "cf"

    review = by_var["my_temp"]
    assert review["action"] == suggest.ACTION_REVIEW
    assert review["basis"] == "units"
    assert set(review["candidates"]) == {
        "air_temperature",
        "air_temperature_max",
        "air_temperature_min",
        "surface_air_temperature",
    }

    assert by_var["energy_flux"]["action"] == suggest.ACTION_UNMAPPED

    single = by_var["rotational"]
    assert single["action"] == suggest.ACTION_REVIEW
    assert single["role"] == "geopotential"


def test_classify_missing_units_reported():
    table = load_table()
    records = _records(("q", {}))
    (result,) = suggest.classify(records, table, family="era5")
    assert result["action"] == suggest.ACTION_MAPPED
    assert result["verdict"] == "missing-units"


def test_draft_yaml_is_a_family_file(tmp_path):
    table = load_table()
    records = _records(
        ("hus", {"units": "1"}), ("energy_flux", {"units": "W m-2"})
    )
    results = suggest.classify(records, table, family="era5")
    draft = suggest.draft_yaml(results, table, project="xx00", family="era5")
    body = "\n".join(
        line
        for line in draft.splitlines()
        if not line.lstrip().startswith("#")
    )
    parsed = yaml.safe_load(body)
    assert parsed["family"] == "era5"
    assert parsed["projects"] == ["xx00"]
    assert parsed["aliases"]["specific_humidity"] == ["q", "hus"]
    assert "unmapped: energy_flux" in draft
    assert suggest.CF_TABLE_URL in draft
    table2 = load_table(path=_override_file(tmp_path, body))
    assert table2.projects["xx00"] == "era5"
    assert [
        a.name for a in table2.variables["specific_humidity"].aliases["era5"]
    ] == [
        "q",
        "hus",
    ]


def _write_nc(path, name, attrs):
    ds = xr.Dataset({name: (("x",), np.zeros(2), attrs)}, coords={"x": [0, 1]})
    ds.to_netcdf(path)


def test_harvest_files_flags_mismatch(tmp_path):
    _write_nc(tmp_path / "a.nc", "t", {"units": "K"})
    _write_nc(tmp_path / "b.nc", "t", {"units": "degC"})
    records = suggest.harvest_files(
        [str(tmp_path / "a.nc"), str(tmp_path / "b.nc")]
    )
    assert records["t"]["n_files"] == 2
    assert records["t"]["mismatch"] is True


def _run_cli(tmp_path, *extra):
    return subprocess.run(
        [sys.executable, SCRIPT, *extra],
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_cli_files_mode_end_to_end(tmp_path):
    _write_nc(tmp_path / "a.nc", "t", {"units": "K"})
    _write_nc(
        tmp_path / "b.nc",
        "weird_temp",
        {"standard_name": "air_temperature", "units": "K"},
    )
    draft_path = tmp_path / "draft.yaml"
    proc = _run_cli(
        tmp_path,
        "--files",
        str(tmp_path / "a.nc"),
        str(tmp_path / "b.nc"),
        "--project",
        "xx00",
        "--out",
        str(draft_path),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "cf-resolved" in proc.stdout
    assert "auto-suggest" in proc.stdout
    draft = draft_path.read_text()
    body = "\n".join(
        line
        for line in draft.splitlines()
        if not line.lstrip().startswith("#")
    )
    parsed = yaml.safe_load(body)
    assert parsed["family"] == "xx00"
    assert parsed["projects"] == ["xx00"]
    assert parsed["aliases"]["air_temperature"] == ["t"]


def test_cli_form_mode_writes_filled_form(tmp_path):
    _write_nc(
        tmp_path / "a.nc", "t", {"units": "K", "long_name": "temperature"}
    )
    form_path = tmp_path / "form.txt"
    proc = _run_cli(
        tmp_path,
        "--files",
        str(tmp_path / "a.nc"),
        "--project",
        "rt52",
        "--family",
        "era5",
        "--form",
        "--out",
        str(form_path),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    text = form_path.read_text()
    assert "project: rt52" in text
    assert "family : era5" in text
    assert "variable name   : t" in text
    assert "units           : K" in text
    assert "standard_name   : none" in text
    assert "long_name       : temperature" in text
    assert "temporal semantics" in text
    assert "proposed canonical role" in text
    assert "known oddities" in text


def test_harvest_spark_index(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    attrs_type = pa.struct(
        [
            pa.field("units", pa.string()),
            pa.field("standard_name", pa.string()),
            pa.field("long_name", pa.string()),
        ]
    )
    var_type = pa.struct(
        [
            pa.field("attributes", attrs_type),
            pa.field("dimensions", pa.list_(pa.string())),
        ]
    )
    schema = pa.schema(
        [
            pa.field("file_uri", pa.string()),
            pa.field(
                "variables",
                pa.struct([pa.field("t", var_type), pa.field("q", var_type)]),
            ),
        ]
    )
    rows = [
        {
            "file_uri": "a.nc",
            "variables": {
                "t": {
                    "attributes": {
                        "units": "K",
                        "standard_name": None,
                        "long_name": "Temperature",
                    },
                    "dimensions": ["time", "lat", "lon"],
                },
                "q": None,
            },
        },
        {
            "file_uri": "b.nc",
            "variables": {
                "t": {
                    "attributes": {
                        "units": "degC",
                        "standard_name": None,
                        "long_name": "Temperature",
                    },
                    "dimensions": ["time", "lat", "lon"],
                },
                "q": {
                    "attributes": {
                        "units": "kg kg-1",
                        "standard_name": "specific_humidity",
                        "long_name": "specific humidity",
                    },
                    "dimensions": ["time", "plev", "lat", "lon"],
                },
            },
        },
    ]
    path = str(tmp_path / "index.parquet")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)

    records = suggest.harvest_spark_index(path, sample=3)
    assert records["t"]["mismatch"] is True
    assert records["t"]["units"] in ("K", "degC")
    assert records["t"]["dims"] == ["time", "lat", "lon"]
    assert records["q"]["mismatch"] is False
    assert records["q"]["standard_name"] == "specific_humidity"
    assert records["q"]["dims"] == ["time", "plev", "lat", "lon"]

    by_var = {
        r["variable"]: r
        for r in suggest.classify(records, load_table(), family="era5")
    }
    assert by_var["q"]["action"] == suggest.ACTION_CF
    assert by_var["t"]["action"] in (
        suggest.ACTION_MAPPED,
        suggest.ACTION_SUGGEST,
    )


def test_cli_requires_a_source():
    proc = subprocess.run(
        [sys.executable, SCRIPT], capture_output=True, text=True
    )
    assert proc.returncode != 0


def _cf_dataset():
    return xr.Dataset(
        dict(
            u=(
                ("plev", "lat", "lon"),
                np.zeros((2, 2, 2)),
                {"standard_name": "eastward_wind", "units": "m s-1"},
            ),
            v=(
                ("plev", "lat", "lon"),
                np.zeros((2, 2, 2)),
                {"standard_name": "northward_wind", "units": "m s-1"},
            ),
            t=(
                ("plev", "lat", "lon"),
                np.zeros((2, 2, 2)),
                {"standard_name": "air_temperature", "units": "K"},
            ),
            q=(
                ("plev", "lat", "lon"),
                np.zeros((2, 2, 2)),
                {"standard_name": "specific_humidity"},
            ),
        ),
        coords=dict(
            plev=("plev", [850.0, 500.0]), lat=[0.0, 1.0], lon=[0.0, 1.0]
        ),
    )


def _cf_less_dataset(project=None):
    ds = xr.Dataset(
        dict(
            u=(("plev", "lat", "lon"), np.zeros((2, 2, 2))),
            v=(("plev", "lat", "lon"), np.zeros((2, 2, 2))),
            t=(("plev", "lat", "lon"), np.zeros((2, 2, 2))),
            q=(("plev", "lat", "lon"), np.zeros((2, 2, 2))),
        ),
        coords=dict(
            plev=("plev", [850.0, 500.0]), lat=[0.0, 1.0], lon=[0.0, 1.0]
        ),
    )
    if project:
        ds.attrs["nci_project"] = project
    return ds


def test_detect_roles_returns_bindings_with_provenance():
    from xr_diag.detection.cf_resolver import detect_roles

    b = detect_roles(_cf_dataset())
    assert b["eastward_wind"].via == "cf"
    assert b["eastward_wind"].variable == "u"
    assert b["eastward_wind"].layer == "cf"
    assert b["eastward_wind"].canonical_units == "m s-1"
    assert b["eastward_wind"].source_units == "m s-1"
    assert b["eastward_wind"].dataset_family is None
    assert b["air_pressure"].via == "synthesis"
    assert b["air_pressure"].variable is None
    assert b["air_pressure"].layer == "synthesis"


def test_family_alias_path_via_project_stamp():
    from xr_diag.detection.cf_resolver import detect_roles

    b = detect_roles(_cf_less_dataset(project="wb00"))
    assert b["eastward_wind"].via == "alias"
    assert b["eastward_wind"].layer == "family:weatherbench"
    assert b["eastward_wind"].dataset_family == "weatherbench"
    assert b["eastward_wind"].variable == "u"
    b2 = detect_roles(_cf_less_dataset(project="wb00"), project="rt52")
    assert b2["eastward_wind"].layer == "family:era5"
    from xr_diag import DatasetInspector

    insp = DatasetInspector(_cf_less_dataset(project="wb00"))
    assert insp.bindings["eastward_wind"].via == "alias"


def test_strictness_tiers():
    from xr_diag.detection.cf_resolver import detect_roles

    ds = _cf_less_dataset()
    all_b = detect_roles(ds)
    assert all_b["eastward_wind"].via == "fallback"
    assert all_b["eastward_wind"].layer == "package:roles.yaml"
    curated = detect_roles(ds, strictness="curated")
    assert "eastward_wind" not in curated
    cf_only = detect_roles(ds, strictness="cf")
    assert "eastward_wind" not in cf_only
    with pytest.raises(ValueError, match="strictness"):
        detect_roles(ds, strictness="bogus")


def test_get_role_data_materialises_transform_and_hint():
    from xr_diag import DatasetInspector

    time = np.array(
        ["2000-01-01", "2000-01-02", "2000-01-03"], dtype="datetime64[D]"
    )
    ds = xr.Dataset(
        dict(
            tp=(
                ("time", "lat", "lon"),
                np.array([0.001, 0.003, 0.002])[:, None, None]
                * np.ones((1, 2, 2)),
            )
        ),
        coords=dict(time=time, lat=[0.0, 1.0], lon=[0.0, 1.0]),
        attrs={"nci_project": "rt52"},
    )
    insp = DatasetInspector(ds)
    b = insp.bindings["precipitation"]
    assert b.via == "alias" and b.transform == "era5_tp_deaccumulate"
    assert b.units_hint == "m" and b.layer == "family:era5"
    da = insp.get_role_data("precipitation")
    assert da.attrs["units"] == "kg m-2"
    np.testing.assert_allclose(da.values[1], 2.0)
    np.testing.assert_allclose(da.values[2], -1.0)
    assert np.isnan(da.values[0]).all()
    raw = insp.detected_roles()["precipitation"]
    assert raw.attrs.get("units") is None
    np.testing.assert_allclose(raw.values[1], 0.003)


def test_get_role_data_gate_rejects_incompatible_units():
    from xr_diag import DatasetInspector

    ds = xr.Dataset(
        dict(
            z=(
                ("plev", "lat", "lon"),
                np.full((2, 2, 2), 1500.0),
                {"units": "m"},
            )
        ),
        coords=dict(
            plev=("plev", [850.0, 500.0]), lat=[0.0, 1.0], lon=[0.0, 1.0]
        ),
    )
    insp = DatasetInspector(ds)
    assert insp.bindings["geopotential"].via == "fallback"
    assert insp.detected_roles()["geopotential"].attrs["units"] == "m"
    with pytest.raises(ValueError, match="not compatible"):
        insp.get_role_data("geopotential")


def test_recipe_roles_all_in_canonical_table():
    """Consistency-as-CI: every recipe role must exist in the canonical map."""
    from xr_diag.registry.loader import recipes_by_id

    table = load_table()
    missing = sorted(
        {need.role for r in recipes_by_id().values() for need in r.needs}
        - set(table.variables)
    )
    assert not missing, (
        f"recipe roles missing from the canonical map: {missing}"
    )


def test_ambiguity_record_report_and_explicit_bind():
    """The structured multi-match record: refusal reason + candidates surface in report() ('ambiguous role: ...'), and DatasetInspector(bind=...) resolves it by naming the placement."""
    from xr_diag import DatasetInspector
    from xr_diag.detection.cf_resolver import detect_roles

    ds = xr.Dataset(
        dict(
            ua10=(
                ("time", "lat", "lon"),
                np.zeros((1, 2, 2)),
                {"standard_name": "eastward_wind"},
            ),
            ua850=(
                ("time", "lat", "lon"),
                np.zeros((1, 2, 2)),
                {"standard_name": "eastward_wind"},
            ),
            va10=(
                ("time", "lat", "lon"),
                np.zeros((1, 2, 2)),
                {"standard_name": "northward_wind"},
            ),
            va850=(
                ("time", "lat", "lon"),
                np.zeros((1, 2, 2)),
                {"standard_name": "northward_wind"},
            ),
        ),
        coords=dict(time=[0], lat=[0.0, 1.0], lon=[0.0, 1.0]),
    )

    amb = []
    b = detect_roles(ds, ambiguities=amb)
    assert "eastward_wind" not in b
    rec = next(a for a in amb if a["role"] == "eastward_wind")
    assert rec["reason"] == "indistinguishable same-shape matches"
    assert [c["variable"] for c in rec["candidates"]] == ["ua10", "ua850"]

    insp = DatasetInspector(ds)
    assert "eastward_wind" not in insp.bindings
    assert any(a["role"] == "eastward_wind" for a in insp.ambiguities)
    missing = insp.report()["wind_speed"]["missing"]
    assert "ambiguous role: eastward_wind" in missing
    assert "ua10, ua850" in missing

    insp2 = DatasetInspector(
        ds, bind={"eastward_wind": "ua850", "northward_wind": "va850"}
    )
    assert insp2.bindings["eastward_wind"].via == "explicit"
    assert insp2.bindings["eastward_wind"].variable == "ua850"
    assert "wind_speed" in insp2.available_products()
    assert insp2.compute("wind_speed").shape[-2:] == (2, 2)
