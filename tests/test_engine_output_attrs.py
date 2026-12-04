"""The recipe boundary must not leak input metadata into the product."""

import numpy as np
import xarray as xr

from xr_diag.compute.engine import DerivationEngine


def _wind_roles():
    shape = (3, 4)
    u = xr.DataArray(
        np.full(shape, 5.0),
        dims=("lat", "lon"),
        attrs={
            "units": "m s-1",
            "long_name": "Eastward Wind",
            "standard_name": "eastward_wind",
        },
    )
    v = xr.DataArray(
        np.full(shape, 0.0),
        dims=("lat", "lon"),
        attrs={
            "units": "m s-1",
            "long_name": "U component of wind",
            "standard_name": "northward_wind",
        },
    )
    return {"eastward_wind": u, "northward_wind": v}


def test_output_does_not_inherit_input_long_name():
    out = DerivationEngine().compute("wind_speed", _wind_roles())
    assert out.attrs.get("long_name") is None


def test_output_does_not_inherit_input_standard_name():
    out = DerivationEngine().compute("wind_speed", _wind_roles())
    assert out.attrs.get("standard_name") is None


def test_output_keeps_name_units_and_values_through_the_purge():
    out = DerivationEngine().compute("wind_speed", _wind_roles())
    assert out.name == "wind_speed"
    assert out.attrs.get("units")
    np.testing.assert_allclose(out.values, 5.0)


def test_pristine_inputs_stay_pristine():
    roles = _wind_roles()
    for da in roles.values():
        da.attrs.pop("long_name")
        da.attrs.pop("standard_name")
    out = DerivationEngine().compute("wind_speed", roles)
    assert out.attrs.get("long_name") is None
    assert out.attrs.get("standard_name") is None
    np.testing.assert_allclose(out.values, 5.0)
