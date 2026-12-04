"""CF-style unit strings -> pint, plus the canonical-compatibility check."""

import re

import pint

_ureg = pint.UnitRegistry()

_HYPHEN_EXP = re.compile(r"([a-zA-Z])\s*-\s*(\d)")
_GLUED_EXP = re.compile(r"([a-zA-Z])(\d)")


def _normalise(text):
    s = str(text).strip()
    s = _HYPHEN_EXP.sub(r"\1**-\2", s)
    s = _GLUED_EXP.sub(r"\1**\2", s)
    return s


def parse_units(text):
    """Return a pint Unit for a CF-style unit string."""
    raw = str(text).strip()
    for candidate in (raw, _normalise(raw)):
        try:
            return _ureg.parse_units(candidate)
        except Exception:
            continue
    raise ValueError(f"unparseable units {text!r}")


def compatible(source, target):
    """True when ``source`` units are pint-convertible to ``target`` units."""
    return parse_units(source).dimensionality == parse_units(target).dimensionality


def same_unit(source, target):
    """True when the strings denote the identical unit (hPa vs millibar)."""
    us, ut = parse_units(source), parse_units(target)
    if us == ut:
        return True
    if us.dimensionality != ut.dimensionality:
        return False
    one = _ureg.Quantity(1, us).to(ut).magnitude
    zero = _ureg.Quantity(0, us).to(ut).magnitude
    return one == 1 and zero == 0
