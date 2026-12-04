"""Regression tests: compute(variable=<source name>) routing."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr


def _wb00_ds(t_attrs=None, with_x=False):
    """Synthetic weatherbench-family dataset: attribute-less ``t`` (like the real wb00 files) unless ``t_attrs`` is given, plus an unbound ``x``."""
    time = pd.date_range("2000-01-01", periods=24, freq="MS")
    values = np.arange(24, dtype="float64")[:, None, None] * np.ones((1, 2, 2))
    t = xr.DataArray(
        values,
        dims=("time", "lat", "lon"),
        coords=dict(time=time, lat=[0.0, 1.0], lon=[0.0, 1.0]),
        attrs=dict(t_attrs) if t_attrs else None,
    )
    ds = t.to_dataset(name="t")
    if with_x:
        ds["x"] = t.copy()
    ds.attrs["nci_project"] = "wb00"
    return ds


def test_bound_source_name_gets_the_family_units_hint():
    from xr_diag import DatasetInspector

    insp = DatasetInspector(_wb00_ds())
    b = insp.bindings["air_temperature"]
    assert (b.variable, b.units_hint, b.via, b.layer) == (
        "t",
        "K",
        "alias",
        "family:weatherbench",
    )
    out = insp.compute("climatology", variable="t")
    assert out.attrs["units"] == "K"


def test_hint_stamp_is_metadata_only():
    from xr_diag import DatasetInspector

    stamped = DatasetInspector(_wb00_ds()).compute("climatology", variable="t")
    explicit = DatasetInspector(_wb00_ds(t_attrs={"units": "K"})).compute(
        "climatology", variable="t"
    )
    np.testing.assert_array_equal(stamped.values, explicit.values)
    assert stamped.attrs["units"] == explicit.attrs["units"] == "K"


def test_linear_trend_composes_units_from_the_stamped_input():
    from xr_diag import DatasetInspector

    out = DatasetInspector(_wb00_ds()).compute("linear_trend", variable="t")
    assert out.attrs["units"] == "K year-1"


def test_unbound_name_keeps_the_raw_handle_path():
    from xr_diag import DatasetInspector
    from xr_diag.compute.statistical_backend import anomaly

    ds = _wb00_ds(with_x=True)
    insp = DatasetInspector(ds)
    assert "x" not in {b.variable for b in insp.bindings.values()}
    out = insp.compute("anomaly", variable="x")
    assert "units" not in out.attrs
    np.testing.assert_array_equal(out.values, anomaly(ds["x"]).values)


def test_ambiguous_stem_is_refused_loudly():
    from xr_diag import DatasetInspector

    insp = DatasetInspector(_wb00_ds(), bind={"specific_humidity": "t"})
    with pytest.raises(ValueError, match="multiple roles"):
        insp.compute("climatology", variable="t")
