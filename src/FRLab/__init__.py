# FRLab.logging.level = logging.INFO (etc.) sets how much FRLab prints; see
# FRLab.Reporting.LoggingSettings. Modules in the package import the standard
# library's logging as usual -- this name exists only as an attribute here,
# and __all__ leaves it out so `from FRLab import *` cannot shadow a caller's
# own `import logging`.
from FRLab.Reporting import settings as logging
from FRLab.Threads import get_num_threads, set_num_threads
from FRLab.FeedbackRegister import FeedbackRegister

# The SAT solver behind sat / enum_models / functionally_equivalent
from FRLab.BooleanLogic.SAT import get_sat_solver, set_sat_solver, using_sat_solver

# FRLab.njit is numba.njit with one more compiler pass, FRLab.NumbaPipeline's
from FRLab.Compilation import NumbaPipeline, njit

# The version is written only in pyproject.toml; the installed distribution
# ("FRLab") reports it. A source tree imported without being installed has no
# distribution to ask.
from importlib.metadata import PackageNotFoundError, version as _distribution_version

try:
    __version__ = _distribution_version("FRLab")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "FeedbackRegister",
    "NumbaPipeline",
    "get_num_threads",
    "get_sat_solver",
    "njit",
    "set_num_threads",
    "set_sat_solver",
    "using_sat_solver",
]
