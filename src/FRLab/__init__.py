# FRLab.logging.level = logging.INFO (etc.) sets how much FRLab prints; see
# FRLab.Reporting.LoggingSettings. Modules in the package import the standard
# library's logging as usual -- this name exists only as an attribute here,
# and __all__ leaves it out so `from FRLab import *` cannot shadow a caller's
# own `import logging`.
from FRLab.Reporting import settings as logging
from FRLab.FeedbackRegister import FeedbackRegister

# The version is written only in pyproject.toml; the installed distribution
# ("frlab") reports it. A source tree imported without being installed has no
# distribution to ask.
from importlib.metadata import PackageNotFoundError, version as _distribution_version

try:
    __version__ = _distribution_version("frlab")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = ["FeedbackRegister"]
