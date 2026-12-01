"""Compatibility shims across the NumPy versions tailwater supports (``numpy>=1.20``)."""
import numpy as np

# NumPy 2.0 renamed ``trapz`` to ``trapezoid``: ``np.trapz`` warns there and is gone from later releases, while
# NumPy 1.x has only ``np.trapz``. Same signature and result in both.
trapezoid = getattr(np, "trapezoid", None) or np.trapz

__all__ = ["trapezoid"]
