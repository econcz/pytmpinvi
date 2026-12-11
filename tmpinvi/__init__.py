"""pytmpinvi: see README.md.

The same estimator is available in R (rtmpinvi), Julia (TMPinvi.jl), MATLAB
(mtmpinvi) and Stata (tmpinvi).
"""

__version__ = "5.1.2"

from .tmpinvi import tmpinvi

__all__ = [
    "tmpinvi",
    "__version__"
]
