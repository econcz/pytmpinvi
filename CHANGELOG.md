# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).


## [5.1.2] – 2026-12-11

### Documentation

- The README and the package docstring name the implementations in R (rtmpinvi), Julia (TMPinvi.jl), MATLAB (mtmpinvi) and Stata (tmpinvi), as their documentation names this package. The code is unchanged.


## [5.1.0] – 2026-12-04

### Added

- Reduced model: `TMPinviResult.converged` and `TMPinviResult.check`, copied from the result of pytmpinv's `tmpinv()` (whether the sweeps settled, and the stopping criterion of the last sweep and the largest residual of a total or known value, each in units of its tolerance).

### Changed

- Requires pytmpinv ≥ 5.1.0, and through it pyclsp ≥ 5.1.0 (componentwise tolerances, connected blocks, range-safe norms; see their changelogs).

### Fixed

- Through pytmpinv, the sweeps of the reduced model stop when the change of every cell is within `tolerance` of its own scale (plus a rounding floor; times q/(1 − q) while they contract slowly by a factor q), instead of `tolerance`·max|x|, which stopped small cells next to large ones far from the fit without a warning (a 4 × 4 table diag(10⁸, 1, 1, 1) with its diagonal known and `reduced=(3, 3)` at 0.40 instead of 1 on the diagonal); a total or known value left unmet while the row and column totals agree issues a *RuntimeWarning*. Found in an external review.
- Through pytmpinv, a NumPy complex number in an `ibounds` pair (e.g. `[(0, np.complex128(2 + 7j))]`) was made real with a *ComplexWarning*; it now raises a *TMPinvInputError* ("bounds must be real, not complex."). Found in an external review.

## [5.0.1] – 2026-12-02

Version 5.0.1 fixes the defects found in an external review of version 5.0.0.

### Changed

- Documentation: the README (restructured, with a short overview of how TMPinvi works before the details), the docstrings and the comments were fact-checked and restyled (shorter paragraphs and lists); the whitespace of the code was tidied, and the code, the comments and the README example code are wrapped at 80 characters. No change in behavior.

### Fixed

- The dimensions of `ival` are checked against the number of totals for every vector-like `b_row` and `b_col` (a vector, or a matrix of one row or column, e.g. a pandas Series or a 1 × m array): 1 × m totals with a conforming `ival` were rejected, and Series totals let a wrongly shaped `ival` through. Found in an external review.
- Requires pytmpinv ≥ 5.0.1.
- Documentation of the trade panel (Example 1): the upper bounds are normal-approximation confidence limits of a mean (illustrative caps); the fitted tables of the two passes are compared cell by cell; the returned `data` keeps the observed values, nine of which lie above their caps; the totals and the bounds alone conflict in 2021 only; R² over the originally missing cells; the reduced model with `r` = 1 only (more than one block).
- Documentation: the sweeps of the reduced model converge toward a least-squares fit of the full problem if every block keeps the nonzero singular directions needed for its least-squares update (as with the default cutoff); with a cutoff `rcond`, applied to each block, the fit depends on the partition `reduced`. Found in a second external review.

## [5.0.0] – 2026-11-23

Version 5.0.0 adapts TMPinvi to pytmpinv 5.0.0 and pyclsp 5.0.0, which enforce bounds on the cells exactly. The preparation of version 5.0.0 — code changes, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

### Added

- `TMPinviResult.replaced`: boolean m × p mask of the cells of `x` set to `replace_value` in `tmpinv()`, copied from `TMPinvResult.replaced` (all *False* if the result passed to `TMPinviResult()` has no such attribute).
- `TMPinviResult.sweeps`: the number of block sweeps of the reduced model, copied from `TMPinvResult.sweeps` (*None* in the full model or if the result passed to `TMPinviResult()` has no such attribute).
- Documentation of `sweep_limit` (pytmpinv 5.0.0), the maximum number of block sweeps of the reduced model, passed through to `tmpinv()`.
- Callable `ibounds`: a function `ibounds(ival)`, called after `preestimation()`, whose return value is used as the bounds (*None* leaves the cells unbounded).
- Validation of `ival` before the estimation: inf raises a *TMPinviInputError* ("ival must not contain inf."), and so does a shape different from (`len(b_row)`·`i`, `len(b_col)`·`j`) if `b_row` and `b_col` are given ("Dimensions of ival and the table (b_row, b_col, i, j) do not match.").
- Documentation of the pass-through of all options of pytmpinv 5.0.0 and pyclsp 5.0.0 (e.g. `zero_diagonal="exact"`, `slack_sign`, `r`, `Z`, `rcond`, `final`, `alpha`, `scale` and CVXPY solver arguments), of the `i` parameter of `summary()`, and of the attributes of the CLSP object passed to `postestimation()` (`status`, `rho`, `residual`, `fixed`, …).
- Test suite `tests/test_tmpinvi.py` (25 tests; references computed with numpy, pytmpinv's `tmpinv()` and pyclsp's CLSP, covering `ival` with missing entries, static, programmatic and callable `ibounds`, *np.nan* sides, exact bounds, the propagation of `replaced` to `data`, the hooks, the reduced model (block sweeps, `sweeps`, `sweep_limit`), `summary()`, the error cases and the validation of `alpha`; runs under pytest or as a script, against the installed package with `TMPINVI_TEST_INSTALLED=1`, with pytmpinv and pyclsp source trees from `TMPINV_SRC` and `CLSP_SRC`).
- CI: a PyPI workflow `pypi.yml` with a `test` job (Python 3.11 and 3.12), on which the release build depends, and a `tests.yml` workflow (push and pull request; Python 3.11, 3.12 and 3.13) that builds the wheel and runs the tests against the installed wheel. Both install pytmpinv ≥ 5.0.0 and pyclsp ≥ 5.0.0 from PyPI.
- Full MIT license text in `LICENSE` (previously only the title line).
- `CHANGELOG.md`; README sections on how TMPinvi works (what it adds, the order of operations, prior cell information, dynamic bounds, hooks, `update`, `replace_value` and `replaced`), six runnable examples with their output, an extended parameter reference, warnings and troubleshooting, limitations, and citation. The README links to `CHANGELOG.md` and `LICENSE` on GitHub (so that the links also work on PyPI), and the project URLs include the changelog.

### Changed

- Requires numpy ≥ 2.0, the minimum of cvxpy ≥ 1.8.1 (the declared numpy ≥ 1.24 could not be installed together with it); the README notes the spurious *RuntimeWarning*s of the NumPy 2.0 and 2.1 wheels on macOS. Through pytmpinv 5.0.0 and pyclsp 5.0.0, error messages end with a period. Found in an external review.
- The bounds in `ibounds` (and `bounds`) are enforced exactly by CLSP through pytmpinv 5.0.0: by bounded-variable least squares in Step 1 and as constraints in Step 2, also in the reduced model. *None*, *np.nan* and ±*np.inf* denote an unbounded side, arrays of shape (m·p, 2) and tuples of pairs are accepted, and malformed bounds raise a *TMPinvInputError*.
- `replace_value` (pytmpinv 5.0.0) applies only to the cells of non-converged fits and to bound violations after the symmetrization, and *None* keeps the estimate; with `update=True`, the replaced cells are carried into `data` only where `ival` is missing.
- `alpha` is a single value in [0, 1] and *None* means α = 1 (pyclsp 5.0.0).
- Reduced model (pytmpinv 5.0.0): the full problem is solved by block-coordinate sweeps, each block fitted by CLSP with the other blocks fixed, so that the result is the least-squares fit of the full model (the totals and the known cells are reproduced if they are consistent with each other and with the bounds); `model` holds the block fits of the last sweep, and `postestimation(model_i, i)` is called for them. README Example 6 shows the sweeps instead of the overshooting independent blocks.
- Docstrings: the known values of `ival` are described as least-squares rows, the bounds as exactly enforced, and the summary line of `tmpinvi()` no longer refers to bound-constrained iterative refinement.
- README: the Quick Example uses a fixed range of years (reproducible output), passes the bounds as an (m·m, 2) array with *np.nan* sides, sets an exact zero diagonal, records ρ of every fit with a postestimation hook, and lists pandas and statsmodels as optional requirements of the example.
- Requires Python ≥ 3.11 and pytmpinv ≥ 5.0.0; classifiers for Python 3.11, 3.12 and 3.13; version 5.0.0 in `pyproject.toml` and `tmpinvi/__init__.py`.

### Fixed

- Through pytmpinv 5.0.0 and pyclsp 5.0.0: with SciPy 1.13 (within the supported range), a table whose cells are all fixed by `ibounds` (e.g. `ibounds=(0, 0)`) raised an untyped *ValueError* ("Internal work array size computation failed: -10"); it now returns the fixed cells. The α = 1 polish no longer accepts a point with a larger objective than the verified solver solution. Found in an external review.
- A masked complex `ival` (`np.ma.array([[1+2j, 1], [1, 1]], mask=False)`) lost its imaginary part with a *ComplexWarning*, and a date in a masked object array (`datetime64("1970-01-02")`) was the known value 1; they now raise a *TMPinviInputError* ("ival must be a 2D numeric array.", "ival must be numeric, not a date or time (convert it to numbers explicitly)."), while masked cells stay missing cells. A cyclic `ival` hit the recursion limit, and a cyclic total was walked forever; they now raise "ival must not contain itself (a cyclic list or array)." (through pytmpinv 5.0.0, "b_row must not contain itself …" as a *TMPinvInputError*). A hook or a callable `ibounds` that cannot be called with its arguments (`preestimation=lambda: None`, or `postestimation` with one argument in the reduced model) raised a *TypeError* inside `tmpinvi()`; it now raises a *TMPinviInputError* before the estimation ("preestimation must accept one argument (ival).", "postestimation must accept two arguments (model, i) in the reduced model."), and an error raised inside a hook is passed on unchanged. Through pytmpinv 5.0.0, an invalid `sweep_limit` of the reduced model raises a *TMPinvInputError*. Found in an external review.
- A masked row inside a list as `ival` (`[np.ma.array([99, 1], mask=[1, 0]), …]`) was used with its hidden value (99 as a known cell), and dates inside an object array as days since 1970; masked entries at any depth of lists, tuples and object arrays are now missing cells (as *np.nan*), and dates or times at any depth raise a *TMPinviInputError*. A conversion method of `ival` that raises an exception (e.g. `__array__`) now raises a *TMPinviInputError* with the original exception as its `__cause__`, and a scalar or such a total together with `ival` (a *TypeError* in `len()` before) is checked by pytmpinv (*TMPinvInputError*). Through pytmpinv 5.0.0, masked totals and dates inside lists raise a *TMPinvInputError*. Found in an external review.
- A masked `ival` (*np.ma*) was used with the hidden values of its masked cells, and dates in `ival` (*datetime64*, *timedelta64*) became their days since 1970; masked cells are now missing cells (as *np.nan*), and dates or times raise a *TMPinviInputError* ("ival must be numeric, not a date or time (convert it to numbers explicitly)."). Through pytmpinv 5.0.0, `tolerance=None` (a *TypeError* before) is the default, an `S` without columns (NumPy's *ValueError* before) is `S=None`, and masked totals and dates raise a *TMPinvInputError*; through pyclsp 5.0.0, an array of solvers raises a *CLSPError*. Found in an external review.
- Through pytmpinv 5.0.0, totals of more than one dimension were flattened (`b_row=np.zeros((2, 2, 2))` gave an 8 × 2 table), `i=1e300` raised NumPy's *OverflowError* and `zero_diagonal=10**400` a *TypeError*; they now raise a *TMPinvInputError* (with `ival`, the dimension check of `ival` comes first). Through pyclsp 5.0.0, the bound tolerance of Step 1 and the equality rows of Step 2 follow the units of `A` as well as those of `b`. Found in an external review.
- `summary(i=…)` (and `summarize()`) converted the block index with `int()` before checking it: a function, a list or a complex number raised a *TypeError*, *np.nan* a *ValueError* and *np.inf* an *OverflowError*, and *True* was accepted as the index 1; `i` must now be a whole number in 0..len(model)−1 that is not a boolean (else a *TMPinviInputError*, checked without a conversion to float, which overflowed for `Fraction(10**400, 1)`; found in a further rerun), and the message gives the range ("i must be in 0..3 for reduced model.", previously "0..4-1"). `display` must be *True*, *False*, 0 or 1 (else a *TMPinviInputError* "display must be True or False."; through pyclsp 5.0.0, an array raised NumPy's *ValueError* and *"no"* printed the summary). Found in a rerun of an external stress test.
- Through pyclsp 5.0.0, a `tolerance` given as a `fractions.Fraction` is stored as a *float* (it raised NumPy's *TypeError* in the fit).
- Through pytmpinv 5.0.0 and pyclsp 5.0.0: bounds that no Step 2 minimizer can reach (e.g. an upper bound of 10¹²) are no longer passed to the solver, whose accuracy they degraded, and α = 0 is solved with CLARABEL instead of ECOS, which was inaccurate on columns of order 10⁻⁶. Found in a rerun of an external stress test.
- Through pyclsp 5.0.0, a boolean `alpha` raises a *CLSPError* (as in rtmpinvi), and so do nested, zero-dimensional or boolean candidates `alphas` of `cv_alpha()` on the CLSP objects in `model`, previously flattened or read as 1.0; the README notes that the effect of 0 < α < 1 depends on the units of the table (see the limitations of pyclsp).
- Integers too large for a float for `i` or `j` raised a *TypeError* from `np.isfinite`; they now raise a *TMPinviInputError*. Through pytmpinv 5.0.0 and pyclsp 5.0.0, Step 2 also checks its equality error in the units of z, and malformed totals and options raise their typed errors; the README reports the memory of the full and the reduced model measured in an external stress test. Found in an external stress test.
- `update="no"` was truthy (rtmpinvi: `FALSE`), and a complex `ival` was made real with a *ComplexWarning*; they now raise a *TMPinviInputError* ("update must be True or False.", "ival must be a 2D numeric array."). Found in a fourth external review.
- Through pytmpinv 5.0.0 and pyclsp 5.0.0: tables in small units give the same estimate (scale-relative bound tolerances of Steps 1 and 2 and residual-sign cutoff of `r` > 1), the KKT check of the bounded Step 1 is weighted by the column lengths, and non-numeric `b_row`, `b_col`, `S`, `b_val`, `replace_value` or `reduced` raise a *TMPinvInputError* instead of numpy's *ValueError* or *TypeError*; see the pyclsp and pytmpinv changelogs.
- Through pytmpinv 5.0.0: empty `ibounds` (also returned by a callable `ibounds`) raised a numpy broadcasting *ValueError*; they now raise a *TMPinvInputError* ("Bounds length 0 …").
- A non-numeric `ival` raised a numpy *ValueError* (now a *TMPinviInputError* "ival must be a 2D numeric array."), `i` and `j` were used unchecked in the dimension check of `ival` (now "i must be a positive whole number."), and the block index of `summary()`/`summarize()` must be whole, as in rtmpinvi 3.0.0.
- An `ival` with the number of cells of the table but a different shape (e.g. transposed) was flattened into a model matrix for the wrong cells; with `update=True`, the mismatch was detected only after the estimation.
- An `ival` with inf failed in `tmpinv()` with a message about `b_val`.
- The selection rows `M` of the known cells were cut from a dense (m·p) × (m·p) identity, about 800 MB for a 100 × 100 table even with one known cell and also in the reduced model; only the k rows are built now (k × m·p), with identical results (found in an external review).
- Through pytmpinv 5.0.0: the reduced model did not reproduce the totals, since the blocks were fitted independently (README Example 6: row sums 1.6 to 2.0 times the row totals; now reproduced up to 2·10⁻¹⁴).
- Through pytmpinv 5.0.0 and pyclsp 5.0.0: with `zero_diagonal=True`, a known diagonal cell in `ival` silently removed its soft row x_kk = 0 (full and reduced model); both rows are now fitted.

### Removed

- Support for Python 3.10.
- Through pytmpinv 5.0.0 and pyclsp 5.0.0: the iterative bound-handling heuristic of `tmpinv()`, `alpha` lists and the NRMSE rule for `alpha=None`.

### Breaking

- pytmpinv ≥ 5.0.0 (and hence pyclsp ≥ 5.0.0), Python ≥ 3.11 and numpy ≥ 2.0 are required.
- Estimates with `ibounds` differ from 4.0.0: they are exact bounded least-squares estimates (Step 1) and, with `final=True`, the bounded table selected by α (Step 2), instead of the result of the heuristic; out-of-bound cells are no longer set to *np.nan* in `x` and `data`.
- `replace_value` has a new scope (non-converged fits and bound violations after the symmetrization), and `replace_value=None` keeps the estimate.
- `alpha` lists, tuples and arrays raise a *CLSPError*, and `alpha=None` means α = 1.
- `ival` with inf, or with a shape different from the table, raises a *TMPinviInputError* before the estimation.
- `S` must have `len(b_row)` + `len(b_col)` rows and uses signed slacks by default, and the reduced model is estimated by block sweeps (different estimates, no block slacks, `model` from the last sweep) and rejects grouped totals (pytmpinv 5.0.0).

## [4.0.0] – 2026-06-07

- Initial release.
