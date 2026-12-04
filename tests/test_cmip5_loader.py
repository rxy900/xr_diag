"""Unit tests for the CMIP5 catalog selection (pure pandas; no intake-esm, no GADI access needed)."""

import pandas as pd
import pytest

from xr_diag.intake_loader import find_cmip5_catalog, select_cmip5_rows

VARS = ("ua", "va", "ta", "hus")


def _catalog(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "model",
            "variable",
            "experiment",
            "frequency",
            "ensemble",
            "realm",
            "version",
            "time_range",
            "path",
        ],
    )


def _access_rows(model="ACCESS1-3", version="v1", prefix="/p"):
    return [
        (
            model,
            v,
            "historical",
            "mon",
            "r1i1p1",
            "atmos",
            version,
            "185001-185912",
            f"{prefix}/{model}/{v}/{version}.nc",
        )
        for v in VARS
    ]


def test_select_prefers_complete_model_over_alphabetical():
    """A model missing one requested variable must never be chosen, even when it sorts first; the complete ACCESS model wins over the fallback."""
    df = _catalog(
        _access_rows(model="AARDVARK-1")[:-1]
        + _access_rows()
        + _access_rows(model="ZEBRA-1")
    )
    paths, info = select_cmip5_rows(df, VARS)
    assert info["model"] == "ACCESS1-3"
    assert len(paths) == len(VARS)
    assert all(f"ACCESS1-3/{v}/" in p for v, p in zip(VARS, paths))


def test_select_falls_back_to_first_complete_model():
    df = _catalog(_access_rows(model="MIROC5") + _access_rows(model="NORWEGIAN-1"))
    _, info = select_cmip5_rows(df, VARS)
    assert info["model"] == "MIROC5"


def test_select_takes_latest_version_per_variable():
    rows = _access_rows(version="v1") + _access_rows(version="v2")
    df = _catalog(rows)
    paths, _ = select_cmip5_rows(df, VARS)
    assert all(p.endswith("/v2.nc") for p in paths)


def test_select_facets_narrow_when_values_present():
    """Facet filters apply only when the preferred value exists: rcp85 rows are excluded, but a catalog missing facet columns still selects."""
    df = _catalog(
        _access_rows()
        + [
            (
                "ACCESS1-3",
                "ua",
                "rcp85",
                "mon",
                "r1i1p1",
                "atmos",
                "v1",
                "206001-206912",
                "/p/rcp85/ua.nc",
            )
        ]
    )
    paths, info = select_cmip5_rows(df, VARS)
    assert info["experiment"] == "historical"
    assert all("rcp85" not in p for p in paths)
    bare = df[["variable", "path"]]
    paths_bare, info_bare = select_cmip5_rows(bare, VARS)
    assert len(paths_bare) == len(VARS)
    assert "model" not in info_bare


def test_select_model_pin_and_errors():
    df = _catalog(_access_rows() + _access_rows(model="MIROC5"))
    _, info = select_cmip5_rows(df, VARS, model="MIROC5")
    assert info["model"] == "MIROC5"
    with pytest.raises(ValueError, match="MIROC9"):
        select_cmip5_rows(df, VARS, model="MIROC9")
    with pytest.raises(ValueError, match="no single model"):
        select_cmip5_rows(
            _catalog(_access_rows(model="A1")[:-1] + _access_rows(model="B1")[:-2]),
            VARS,
        )
    with pytest.raises(ValueError, match="no catalog rows"):
        select_cmip5_rows(df, ("wibble",))


def test_select_alternative_column_names():
    """The dk92 schema is unverified: variable/path/model columns are probed under several standard spellings."""
    df = pd.DataFrame(
        [
            {"variable_id": v, "file_path": f"/q/{v}.nc", "source_id": "GFDL-ESM2M"}
            for v in VARS
        ]
    )
    paths, info = select_cmip5_rows(df, VARS)
    assert paths == [f"/q/{v}.nc" for v in VARS]
    assert info["model"] == "GFDL-ESM2M"


def test_find_cmip5_catalog_probe_and_errors(tmp_path, monkeypatch):
    assert find_cmip5_catalog("rr3", catalog="/explicit/catalog.json") == (
        "/explicit/catalog.json"
    )
    monkeypatch.setattr("xr_diag.intake_loader._CMIP5_ESM_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="ls "):
        find_cmip5_catalog("rr3")
    probed = tmp_path / "cmip5-rr3" / "catalog.json"
    probed.parent.mkdir(parents=True)
    probed.write_text("{}")
    assert find_cmip5_catalog("rr3") == str(probed)
    with pytest.raises(ValueError, match="no esm catalog found for cmip5-zz99"):
        find_cmip5_catalog("zz99")
