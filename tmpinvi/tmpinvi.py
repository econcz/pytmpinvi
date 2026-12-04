import datetime
import inspect
import numbers
import numpy as np
from typing import Any, Callable

from tmpinv import tmpinv

class TMPinviInputError(Exception):
    """
    Exception raised for malformed or missing input of tmpinvi() or of
    TMPinviResult.summary().

    The message and an optional error code are stored as attributes;
    str() appends the code, and as_dict() returns both for structured
    logging.

    Parameters
    ----------
    message : str, optional
        Description of the error. Defaults to a generic TMPinvi message.

    code : int or str, optional
        Optional error code or identifier for downstream handling.

    Attributes
    ----------
    message : str
        Human-readable error message.

    code : int or str
        Optional error code for custom handling or debugging.

    Usage
    -----
    raise TMPinviInputError("ival must be a 2D array", code=201)
    """
    def __init__(
        self,
        message: str = "An error occurred in TMPinvi",
        code: int | str | None = None,
    ):
        self.message = message
        self.code    = code
        full_message = (f"{message} (Code: {code})" if code is not None
                        else message)
        super().__init__(full_message)

    def __str__(self) -> str:
        return (self.message if self.code is None
                else f"{self.message} [Code: {self.code}]")

    def as_dict(self) -> dict:
        """
        Return the error as a dictionary for structured logging or JSON output.
        """
        return {"error": self.message, "code": self.code}

class TMPinviResult:
    """
    Result container of tmpinvi().

    Attributes
    ----------
    full : bool
        Indicates if this result comes from the full (non-reduced) model.

    model : CLSP or list of CLSP
        A single CLSP object in the full model, or a list of CLSP objects,
        one per block (row-block by row-block), in the reduced model: the
        block fits of the last sweep.

    x : np.ndarray
        The fitted table of shape (m, p): every cell comes from the fit,
        including the cells observed in `ival` (symmetrized if
        symmetric=True, with `replace_value` in the replaced cells).

    data : np.ndarray
        Processed output matrix of shape (m, p). If `update=True` and
        `ival` is supplied in `tmpinvi()`, `data` is `ival` with only its
        missing entries replaced by the fitted values from `x`, so that
        the observed cells keep their observed values. Otherwise, `data`
        is the fitted table `x`.

    replaced : np.ndarray
        Boolean mask of shape (m, p) of the cells of `x` set to
        `replace_value` in `tmpinv()` (all False if none).

    sweeps : int or None
        Number of block sweeps in the reduced model (None in the full
        model).

    converged : bool or None
        Reduced model: True if the sweeps settled within `sweep_limit`,
        every block fit of the last sweep converged and no cell was
        replaced (copied from `tmpinv()`); None in the full model.

    check : dict or None
        Reduced model: "change", the stopping criterion of the last sweep,
        and "residual", the largest residual of a total or known value of
        `x`, each in units of its tolerance (≤ 1: settled, met; copied
        from `tmpinv()`); None in the full model.
    """
    def __init__(self, result, data: np.ndarray):
        self.full      = result.full
        self.model     = result.model
        self.x         = np.asarray(result.x, dtype=np.float64)
        self.data      = data
        self.replaced  = (np.zeros(self.x.shape, dtype=bool)
                          if getattr(result, "replaced", None) is None
                          else np.asarray(result.replaced, dtype=bool))
        self.sweeps    = getattr(result, "sweeps", None)
        self.converged = getattr(result, "converged", None)
        self.check     = getattr(result, "check", None)

    def summarize(self, i: int | None = None, display: bool = False):
        """
        An alias of summary().
        """
        return self.summary(i=i, display=display)

    def summary(self, i: int | None = None, display: bool = False):
        """
        Return or print the summary of the CLSP fit (of block `i` in the
        reduced model).

        Parameters
        ----------
        i : int or None, default = None
            Index of a reduced-block model in `model` (reduced model only),
            a whole number in 0..len(model)-1 (else a TMPinviInputError).
        display : bool, default = False
            If True, prints the summary instead of returning a dictionary
            (True, False, 0 or 1, else a TMPinviInputError).
        """
        # True, False, 0 or 1, as in pyclsp
        if not (isinstance(display, (bool, np.bool_)) or
                (isinstance(display, numbers.Integral) and
                 display in (0, 1))):
            raise TMPinviInputError("display must be True or False.")
        display = bool(display)
        if not isinstance(self.model, list):
            return self.model.summarize(display=display)
        if i is None:
            raise TMPinviInputError("Reduced model: please supply the block " +
                                   "index using i=#.")
        return (self.model[_block(i, len(self.model))]
                .summarize(display=display))

def tmpinvi(
    ival: Any = None,
    ibounds: Any | Callable[[np.ndarray | None], Any] = None,
    preestimation: Callable[[np.ndarray | None], Any] | None = None,
    postestimation: Callable[..., Any] | None = None,
    update: bool = False,
    *args,
    **kwargs,
) -> TMPinviResult:
    """
    Solve an interactive tabular matrix estimation problem via Convex Least
    Squares Programming (CLSP) with exactly enforced cell-value bounds.

    tmpinvi() estimates the model of tmpinv() and adds prior cell
    information (`ival`), dynamic bounds (`ibounds`), hooks called before
    and after the estimation and the completion of `ival` (`update`).

    Parameters
    ----------
    ival : array_like or None, default = None
        Prior information on known cell values, an m × p matrix with
        np.nan for the missing cells. If supplied and not entirely
        missing, `ival` is flattened (row-major) and used to construct
        `b_val` and the corresponding identity-subset model matrix `M`.
        The known values are least-squares rows, like the totals.

        - Missing entries (np.nan, also the masked entries of an np.ma
          array, inside lists, tuples and object arrays as well) are
          ignored. If all entries are missing, no prior information is
          used, and `b_val` and `M` are not passed to `tmpinv()`.
        - When `ival` is provided, it overrides any `b_val` or `M`
          arguments supplied through keyword arguments.
        - `ival` must have the shape of the table (m, p) and must not
          contain inf. Dates and times at any depth (also unmasked
          entries of a masked array), complex values and a list or array
          that contains itself raise a TMPinviInputError.
    ibounds : tuple, list, np.ndarray, callable or None, default = None
        Dynamic cell-value bounds passed to `tmpinv(bounds=...)`. The
        object supplied to `ibounds` may be created or modified
        programmatically (e.g. within `preestimation()`). A single pair
        (low, high) is applied to all cells; a list of m * p pairs
        (row-major) or an array of shape (m * p, 2) gives cell-specific
        bounds. None, np.nan and ±np.inf denote an unbounded side; low =
        high fixes a cell. If callable, it is called as `ibounds(ival)`
        after `preestimation()`, and its return value is used as the
        bounds. The bounds are enforced exactly by CLSP. When `ibounds`
        is not None, it overrides any `bounds` argument supplied through
        keyword arguments.
    preestimation : callable or None, default = None
        A function executed prior to model estimation. If supplied, it is
        called as `preestimation(ival)` and may perform arbitrary
        preparatory steps, such as constructing dynamic bounds or
        modifying objects in the calling environment. The return value is
        ignored. A callable `ibounds`, `preestimation` or `postestimation`
        that cannot be called with its arguments raises a
        TMPinviInputError before the estimation; an error raised inside it
        is passed on unchanged.
    postestimation : callable or None, default = None
        A function executed after model estimation. For a full model, it
        is called as `postestimation(model)`; for reduced (block-wise)
        models, as `postestimation(model_i, i)` for each block index `i`
        (the block fits of the last sweep). The model is the fitted CLSP
        object (with `x`, `status`, `rho`, `residual`, `fixed`, ...),
        before the symmetrization and the replacement of `tmpinv()`. The
        return value is ignored.
    update : bool, default = False
        If True and `ival` is supplied, `result.data` is `ival` with only
        its missing entries (np.nan) replaced by the corresponding fitted
        values from `result.x`; the observed cells keep their observed
        values. If False, `result.data` is the fitted table `result.x`.
        Cells set to `replace_value` in `result.x` are carried into
        `result.data` only where `ival` is missing.
    *args, **kwargs : additional arguments
        Passed directly to tmpinv() and CLSP (e.g. b_row, b_col, S, i, j,
        zero_diagonal, reduced, sweep_limit, symmetric, replace_value,
        tolerance, iteration_limit, r, Z, rcond, final, alpha, scale,
        slack_sign and CVXPY solver arguments).

    Returns
    -------
    TMPinviResult
        An object containing the fitted CLSP model(s), the fitted table
        `x`, the mask `replaced`, the number of block sweeps `sweeps`, the
        flag `converged` and the dict `check` (reduced model) and the
        processed matrix `data` (`ival` completed from `x` if
        `update=True` and `ival` is supplied, otherwise `x`).

    Notes
    -----
    - Reduced model (`reduced`, `sweep_limit`): as in `tmpinv()`, the
      sweeps stop when the change of every cell is within `tolerance` of
      its own scale plus a rounding floor (times q/(1 - q) while they
      contract slowly by a factor q), with a RuntimeWarning at
      `sweep_limit` (default 100). The known values of `ival` and the
      totals are then checked (`check`): a RuntimeWarning is issued if
      one is unmet while the row and column totals agree (known values
      or bounds that conflict with the totals, or sweeps that stopped far
      from the fit); totals that disagree are fitted by least squares
      without a warning.

    Examples
    --------
    >>> import numpy as np
    >>> from tmpinvi import tmpinvi
    >>> # AP (TM) 3 x 3 with known totals, three known cells (ival) and x >= 0;
    >>> # the missing cells of ival are completed by the estimates (update)
    >>> ival   = np.array([[np.nan, 2, np.nan], [1, np.nan, np.nan],
    ...                    [np.nan, np.nan, 3]])
    >>> result = tmpinvi(ival=ival, b_row=[6, 5, 6], b_col=[3, 6, 8],
    ...                  ibounds=(0, None), update=True)
    >>> print(np.round(result.data, 4))
    [[1.1667 2.     2.8333]
     [1.     1.8333 2.1667]
     [0.8333 2.1667 3.    ]]
    """
    # (ival) Check the options and convert ival to a float64 array
    if not (isinstance(update, (bool, np.bool_)) or
            (isinstance(update, numbers.Integral) and update in (0, 1))):
        raise TMPinviInputError("update must be True or False.")
    if ival is not None:
        try:
            # masked entries become np.nan, at any depth
            ival = _missing(ival)
            # a date or time would give days or seconds since 1970
            if np.asarray(ival).dtype.kind in "mM":
                raise TMPinviInputError("ival must be numeric, not a date "
                                        "or time (convert it to numbers "
                                        "explicitly).")
            # a complex number would drop the imaginary part
            if np.iscomplexobj(ival):
                raise ValueError
            ival = np.asarray(ival, dtype=np.float64)
        except TMPinviInputError:
            raise
        except (TypeError, ValueError, OverflowError):
            raise TMPinviInputError("ival must be a 2D numeric array.")
        except Exception as e:
            # e.g. a RuntimeError of its __array__
            raise TMPinviInputError(f"ival could not be converted to a "
                                    f"numeric array ({type(e).__name__}: "
                                    f"{e}).") from e
        if ival.ndim != 2:
            raise TMPinviInputError("ival must be a 2D array.")
        if np.isinf(ival).any():
            raise TMPinviInputError("ival must not contain inf.")
        # the totals as tmpinv() reads them (a vector or a matrix of one
        # row or column, e.g. a pandas Series); others are checked there
        n_row, n_col = (_n_totals(v) for v in (kwargs.get("b_row"),
                                               kwargs.get("b_col")))
        if (n_row is not None and n_col is not None and
            ival.shape != (n_row * _whole(kwargs.get("i", 1), "i"),
                           n_col * _whole(kwargs.get("j", 1), "j"))):
            raise TMPinviInputError("Dimensions of ival and the table "
                                    "(b_row, b_col, i, j) do not match.")
        kwargs.pop("b_val", None)
        kwargs.pop("M", None)
    if ibounds is not None:
        kwargs.pop("bounds", None)
    if preestimation is not None and not callable(preestimation):
        raise TMPinviInputError("preestimation must be callable.")
    if postestimation is not None and not callable(postestimation):
        raise TMPinviInputError("postestimation must be callable.")
    if preestimation is not None and not _accepts(preestimation, 1):
        raise TMPinviInputError("preestimation must accept one argument "
                                "(ival).")
    if callable(ibounds) and not _accepts(ibounds, 1):
        raise TMPinviInputError("ibounds must accept one argument (ival).")
    # postestimation is called as (model) or as (model_i, i)
    if postestimation is not None:
        if kwargs.get("reduced") is None:
            if not _accepts(postestimation, 1):
                raise TMPinviInputError("postestimation must accept one "
                                        "argument (model).")
        elif not _accepts(postestimation, 2):
            raise TMPinviInputError("postestimation must accept two "
                                    "arguments (model, i) in the reduced "
                                    "model.")

    # call preestimation(ival); its changes of ival in place are used
    if preestimation is not None:
        preestimation(ival)

    # (M), (b_val) The known cells of ival as model rows (row-major)
    if ival is not None:
        if not np.all(np.isnan(ival)):
            b_raw           = ival.ravel(order="C")
            idx             = ~np.isnan(b_raw)
            kwargs["b_val"] = b_raw[idx].reshape(-1, 1)
            cells           = np.flatnonzero(idx)
            # rows of I only; the full I is never built
            M               = np.zeros((cells.size, b_raw.size),
                                       dtype=np.float64)
            M[np.arange(cells.size), cells] = 1.0
            kwargs["M"] = M

    # (ibounds) A callable ibounds is called after preestimation()
    if callable(ibounds):
        ibounds = ibounds(ival)

    # (result) Estimate the model with tmpinv()
    if ibounds is not None:
        kwargs["bounds"] = ibounds
    result = tmpinv(*args, **kwargs)

    # call postestimation with the full fit or with each block fit
    if postestimation is not None:
        if result.full:
            postestimation(result.model)
        else:
            for i, model_i in enumerate(result.model):
                postestimation(model_i, i)

    # (data) ival with its missing cells filled from result.x, or result.x
    x = np.asarray(result.x, dtype=np.float64)
    if update and ival is not None:
        if ival.shape != x.shape:
            raise TMPinviInputError(
                "Dimensions of ival and result.x do not match."
            )
        data          = ival.copy()
        missing       = np.isnan(data)
        data[missing] = x[missing]
    else:
        data = x

    return TMPinviResult(result, data)

def _block(i, n):
    """
    Return the block index `i` as an int if it is a scalar, finite whole
    number in 0..n-1; otherwise raise a TMPinviInputError, also for bools,
    strings, lists, complex numbers and functions, which int() would
    convert or reject with a TypeError.
    """
    # nan, inf: False; no float(), which overflows for a Fraction(10**400)
    if (isinstance(i, (bool, np.bool_)) or
        not isinstance(i, numbers.Real) or
        not 0 <= i <= n - 1 or i != int(i)):
        raise TMPinviInputError(f"i must be in 0..{n - 1} for reduced model.")
    return int(i)

def _accepts(f, n):
    """
    Return False if the callable `f` cannot be called with `n` positional
    arguments (e.g. lambda: None as preestimation, which is called with
    ival); True otherwise, also if its signature cannot be read (some
    built-ins). An error raised inside `f` is not caught by tmpinvi().
    """
    try:
        sig = inspect.signature(f)
    except (TypeError, ValueError):                    # no signature
        return True
    try:
        sig.bind(*range(n))
    except TypeError:
        return False
    return True

def _missing(x, path=frozenset()):
    """
    Return `x` with its masked entries (np.ma) replaced by np.nan.

    Masked entries are missing cells of `ival`, also inside lists, tuples
    and object arrays (np.asarray() would use their hidden values).

    - A date or time (datetime64, timedelta64, datetime.date, .time,
      .timedelta) at any depth, also an unmasked entry of a masked object
      array, raises a TMPinviInputError.
    - A list or object array that contains itself raises a
      TMPinviInputError (`path`: the ids of the enclosing containers).
    - A masked complex array raises a ValueError, as a complex ival does
      (astype() would drop the imaginary part).
    """
    when = (np.datetime64, np.timedelta64, datetime.date, datetime.time,
            datetime.timedelta)
    if x is np.ma.masked:
        return np.nan
    if isinstance(x, when) or (isinstance(x, np.ndarray) and
                               x.dtype.kind in "mM"):
        raise TMPinviInputError("ival must be numeric, not a date or time "
                                "(convert it to numbers explicitly).")
    if np.ma.isMaskedArray(x) and x.dtype != object:
        # astype() would turn 1+2j into 1 (with a ComplexWarning)
        if x.dtype.kind == "c":
            raise ValueError
        return np.ma.filled(x.astype(np.float64), np.nan)
    if not (isinstance(x, (list, tuple)) or
            (isinstance(x, np.ndarray) and x.dtype == object)):
        return x
    if id(x) in path:                                  # inside itself
        raise TMPinviInputError("ival must not contain itself (a cyclic "
                                "list or array).")
    path = path | {id(x)}
    if isinstance(x, (list, tuple)):
        return [_missing(v, path) for v in x]
    # all False if x is not masked; its entries, not rows
    mask = np.ma.getmaskarray(x)
    out  = np.empty(x.shape, dtype=object)
    for k, v in np.ndenumerate(np.ma.getdata(x)):
        # masked: np.nan; unmasked: checked (astype() made a date a number)
        out[k] = np.nan if mask[k] else _missing(v, path)
    return out

def _n_totals(v):
    """
    Return the number of totals in `v` as tmpinv() counts them (a vector
    or a matrix of one row or column), or None for the inputs that the
    check of ival skips and tmpinv() checks itself (None, a scalar, a
    2 × 2 matrix or a non-numeric object).
    """
    if v is None:
        return None
    try:
        a = np.asarray(v, dtype=np.float64)
    except Exception:
        return None
    if a.ndim == 0 or a.ndim > 2 or (a.ndim == 2 and min(a.shape) > 1):
        return None
    return a.size

def _whole(x, name):
    """
    Return `x` as an int if it is a scalar, finite, positive whole number;
    otherwise raise a TMPinviInputError.
    """
    if (isinstance(x, (bool, np.bool_)) or
        not isinstance(x, numbers.Real) or
        not (isinstance(x, numbers.Integral) or np.isfinite(x)) or
        x < 1 or x != int(x)):                         # 10**400: no float
        raise TMPinviInputError(f"{name} must be a positive whole number.")
    return int(x)
