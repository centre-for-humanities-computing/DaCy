"""Deprecated: the name lists moved to :mod:`dacy.resources.names`."""

import warnings

from ..resources.names import danish_names as danish_names
from ..resources.names import female_names as female_names
from ..resources.names import load_names as load_names
from ..resources.names import male_names as male_names
from ..resources.names import muslim_names as muslim_names

warnings.warn(
    "dacy.datasets.names is deprecated and will be removed in a future version. "
    "Use dacy.resources.names instead.",
    DeprecationWarning,
    stacklevel=2,
)
