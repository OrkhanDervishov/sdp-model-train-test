"""SADER public API; importing a data utility does not initialize model dependencies."""

__version__ = "0.1.0"


def __getattr__(name):
    if name == "DiffusionEngine":
        from .models import DiffusionEngine
        return DiffusionEngine
    if name in {"get_configs_path", "instantiate_from_config"}:
        from . import util
        return getattr(util, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
