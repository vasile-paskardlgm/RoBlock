"""Shared validation for dimensions and configuration values."""

import math
from numbers import Integral, Real


def validate_positive_int(value, name):
    """Return a positive integer or raise a configuration error."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def validate_nonnegative_int(value, name):
    """Return a nonnegative integer, including automatic-count sentinels."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")
    return int(value)


def validate_nonnegative_float(value, name):
    """Return a finite, nonnegative real value."""
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or value < 0):
        raise ValueError(f"{name} must be a finite, nonnegative number.")
    return float(value)


def validate_hidden_dims(values, name, allow_empty=False):
    """Validate and copy a list of hidden dimensions."""
    if not isinstance(values, (list, tuple)) or (not values and not allow_empty):
        qualifier = "a list" if allow_empty else "a nonempty list"
        raise ValueError(f"{name} must be {qualifier} of positive integers.")
    return [validate_positive_int(value, name) for value in values]


def validate_bool(value, name):
    """Require an actual boolean instead of truthiness-based coercion."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean.")
    return value
