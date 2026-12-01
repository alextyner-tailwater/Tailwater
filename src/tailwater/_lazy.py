"""Deferred imports for heavy optional dependencies (torch), so ``import tailwater`` stays light."""
import functools
import importlib


class LazyModule:
    """Stands in for a module and imports it on first attribute access."""

    def __init__(self, name, hint=None):
        self._name, self._hint, self._mod = name, hint, None

    def _load(self):
        if self._mod is None:
            try:
                self._mod = importlib.import_module(self._name)
            except ImportError as e:
                msg = f"This feature needs `{self._name}`"
                raise ImportError(msg + (f": {self._hint}" if self._hint else ".")) from e
        return self._mod

    def __getattr__(self, attr):
        return getattr(self._load(), attr)

    def __repr__(self):
        return f"<lazy module {self._name!r}{' (loaded)' if self._mod else ''}>"


torch = LazyModule("torch", 'install the ML extras: pip install "tailwater[ml]"')


def no_grad(fn):
    """``@torch.no_grad()`` that does not import torch until the function is called."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        import torch as _t
        with _t.no_grad():
            return fn(*args, **kwargs)
    return wrapper
