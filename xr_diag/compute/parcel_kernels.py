"""Registered parcel kernels: the pluggable column evaluators behind the cape / cin / surface_cape products."""

import os

import numpy as np

import metpy.calc as mpcalc
import metpy.constants as mpconsts
from metpy.calc import (
    dewpoint_from_specific_humidity,
    lcl as mp_lcl,
    parcel_profile,
    saturation_mixing_ratio,
    virtual_temperature,
    virtual_temperature_from_dewpoint,
)
from metpy.units import units as u

RD = float(mpconsts.Rd.magnitude)
TRAP = getattr(np, "trapezoid", None) or np.trapz


def _dtv_profiles(p, t, q):
    """Plain-grid Tv excess (parcel minus env) in K + both LCLs."""
    P = np.asarray(p, float) * u.hPa
    T = np.asarray(t, float) * u.kelvin
    Q = np.asarray(q, float) * u.dimensionless
    td = dewpoint_from_specific_humidity(P, Q)
    prof = parcel_profile(P, T[0], td[0])
    lcl_raw = float(np.asarray(mp_lcl(P[0], T[0], td[0])[0].magnitude))
    below = P > lcl_raw * u.hPa
    w_par = np.where(
        below,
        saturation_mixing_ratio(P[0], td[0]),
        saturation_mixing_ratio(P, prof),
    )
    tv_env = np.asarray(
        virtual_temperature_from_dewpoint(P, T, td).to("K").magnitude, float
    )
    tv_par = np.asarray(
        virtual_temperature(prof, w_par).to("K").magnitude, float
    )
    lcl_tv = float(
        np.asarray(mp_lcl(P[0], tv_par[0] * u.kelvin, td[0])[0].magnitude)
    )
    return lcl_raw, lcl_tv, tv_par - tv_env, tv_par, tv_env


def _scan_crossings(lnp, dtv, start, direction):
    """Adjacent-pair sign changes from pair index ``start``."""
    xs = []
    for i in range(start, len(dtv) - 1):
        f0, f1 = dtv[i], dtv[i + 1]
        hit = (f0 <= 0.0 < f1) if direction > 0 else (f0 >= 0.0 > f1)
        if hit:
            frac = (0.0 - f0) / (f1 - f0)
            xs.append(float(lnp[i] + frac * (lnp[i + 1] - lnp[i])))
    return np.asarray(xs, float)


def _manual_lfc(lnp, p, dtv, tv_par, tv_env, lcl_tv):
    """lfc(which='bottom') semantics on the plain grid."""
    skip0 = bool(np.isclose(tv_par[0], tv_env[0]))
    start = 1 if skip0 else 0
    x = _scan_crossings(lnp, dtv, start, +1)
    if x.size == 0:
        mask = p < lcl_tv
        if not mask.any() or np.all(dtv[mask] <= 0.0):
            return float("nan"), float("nan")
        return float(lcl_tv), float(np.log(lcl_tv))
    above = x[x < np.log(lcl_tv)]
    if above.size == 0:
        xe = _scan_crossings(lnp, dtv, 1, -1)
        if xe.size and float(np.exp(np.min(xe))) > lcl_tv:
            return float("nan"), float("nan")
        return float(lcl_tv), float(np.log(lcl_tv))
    return float(np.exp(above[0])), float(above[0])


def _manual_el(lnp, dtv, lcl_tv):
    """el(which='top') semantics on the plain grid; (pressure, lnp)."""
    if dtv[-1] > 0.0:
        return float("nan"), float("nan")
    x = _scan_crossings(lnp, dtv, 1, -1)
    if x.size == 0:
        return float("nan"), float("nan")
    above = x[x < np.log(lcl_tv)]
    if above.size == 0:
        return float("nan"), float("nan")
    return float(np.exp(above[-1])), float(above[-1])


def _band_integral(lnp, dtv, lo_lnp, hi_lnp, crossings_lnp):
    """Rd * trapz(dtv, d(ln p)) over [lo_lnp, hi_lnp] (ascending)."""
    o = np.argsort(lnp)
    lp, f = lnp[o], dtv[o]
    nodes = np.sort(np.concatenate([lp, np.asarray(crossings_lnp, float)]))
    nodes = nodes[(nodes >= lo_lnp - 1e-9) & (nodes <= hi_lnp + 1e-9)]
    nodes = nodes[np.concatenate(([True], np.diff(nodes) > 1e-12))]
    if nodes.size < 2:
        return 0.0
    fv = np.interp(nodes, lp, f)
    return RD * float(TRAP(fv, nodes))


def _manual_parcel_cape_cin(mode, p, t, q):
    """The transparent kernel: (cape, cin) per column, J/kg."""
    try:
        p = np.asarray(p, float)
        t = np.asarray(t, float)
        q = np.asarray(q, float)
        lcl_raw, lcl_tv, dtv, tv_par, tv_env = _dtv_profiles(p, t, q)
        lnp = np.log(p)
        lfc_p, x_lfc = _manual_lfc(lnp, p, dtv, tv_par, tv_env, lcl_tv)
        if not np.isfinite(lfc_p):
            return 0.0
        el_p, x_el = _manual_el(lnp, dtv, lcl_tv)
        if not np.isfinite(el_p):
            x_el = float(lnp[-1])
        allx = np.sort(
            np.concatenate(
                [
                    _scan_crossings(lnp, dtv, 1, +1),
                    _scan_crossings(lnp, dtv, 1, -1),
                ]
            )
        )
        cape = _band_integral(lnp, dtv, x_el, x_lfc, allx)
        cin = _band_integral(lnp, dtv, x_lfc, float(lnp[0]), allx)
        if cin > 0.0:
            cin = 0.0
        return float(cape if mode in ("cape", "surface_cape") else cin)
    except Exception:
        return float("nan")


def _metpy_parcel_cape_cin(mode, p, t, q):
    """The shipped evaluation, moved verbatim from ``_parcel_column`` (same ops, same call order) so the default kernel's outputs stay bit-identical to the original inlined path."""
    P = p * u.hPa
    T = t * u.kelvin
    Q = q * u.dimensionless
    td = mpcalc.dewpoint_from_specific_humidity(P, Q)
    c, ci = mpcalc.surface_based_cape_cin(P, T, td)
    if mode == "cin":
        return float(ci.magnitude)
    return float(c.magnitude)


class KernelSpec:
    """One registered parcel kernel: the per-column entry plus its documentation."""

    __slots__ = ("id", "function", "modes", "description", "provenance")

    def __init__(self, id, function, modes, description, provenance):
        self.id = id
        self.function = function
        self.modes = tuple(modes)
        self.description = description
        self.provenance = provenance


PARCEL_KERNELS = {
    "metpy": KernelSpec(
        id="metpy",
        function=_metpy_parcel_cape_cin,
        modes=("cape", "cin", "surface_cape"),
        description=(
            "MetPy surface_based_cape_cin on the column as loaded "
            "(the shipped evaluation)"
        ),
        provenance=(
            "the shipped evaluation path; the direct-MetPy tests pin it"
        ),
    ),
    "manual": KernelSpec(
        id="manual",
        function=_manual_parcel_cape_cin,
        modes=("cape", "cin", "surface_cape"),
        description=(
            "transparent ln-p trapezoid kernel: plain-grid virtual-"
            "temperature excess, manual bottom-up LFC/EL crossing "
            "scan, CAPE = Rd*trapz(dTv, d(-ln p)) over [EL, LFC]"
        ),
        provenance=(
            "validated against MetPy 1.7.1: 403/403 columns bit-exact "
            "vs plain cape_cin including the LFC=LCL sliver "
            "convention; the repair case is anchored (band_argmax: "
            "noded 0, plain 3269.11)"
        ),
    ),
}

PARCEL_KERNEL_DEFAULT = "metpy"


def _parcel_kernel():
    """Resolve the active kernel spec: ``XR_DIAG_PARCEL_KERNEL`` overrides the shipped default; an id outside the registry degrades to the default (the ``_parcel_splits`` pattern)."""
    kid = os.environ.get("XR_DIAG_PARCEL_KERNEL", PARCEL_KERNEL_DEFAULT)
    return PARCEL_KERNELS.get(kid) or PARCEL_KERNELS[PARCEL_KERNEL_DEFAULT]


def available_parcel_kernels():
    """The registry as (id, is_default, description, provenance) tuples, in registry order, for the docs and the UI."""
    return [
        (
            spec.id,
            spec.id == PARCEL_KERNEL_DEFAULT,
            spec.description,
            spec.provenance,
        )
        for spec in PARCEL_KERNELS.values()
    ]
