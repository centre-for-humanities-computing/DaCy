import warnings
from typing import Any

from .dacy_data import download_dacy_data, load_dacy_data
from .dane import dane

__all__ = ["dane", "download_dacy_data", "load_dacy_data"]

# the name lists moved to dacy.resources (#323); these imports are kept for compatibility
_MOVED_TO_RESOURCES = ("danish_names", "female_names", "load_names", "male_names", "muslim_names")


def __getattr__(name: str) -> Any:
    if name in _MOVED_TO_RESOURCES:
        warnings.warn(
            f"dacy.datasets.{name} is deprecated and will be removed in a future version. "
            f"Use dacy.resources.{name} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        from .. import resources

        return getattr(resources, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
