# Interactive Tabular Matrix Problems via Pseudoinverse Estimation

**Interactive Tabular Matrix Problems via Pseudoinverse Estimation (TMPinvi)** is an interactive wrapper for the `tmpinv()` function of the [pytmpinv](https://pypi.org/project/pytmpinv/ "Tabular Matrix Problems via Pseudoinverse Estimation") package, a two-step estimator based on CLSP (a pseudoinverse projection followed by a convex correction). It estimates tables with known row and column totals, such as allocation problems, transaction matrices and input–output tables, and is designed for repeated use, e.g. completing a panel of tables in loops over years, regions or iterations of a data-completion workflow.

TMPinvi takes the prior cell information as a matrix with *np.nan* for the missing cells, accepts bounds that are computed from the data or by a function, calls user functions before and after each fit and returns the input matrix with its missing cells filled.

The method is described in Bolotov (2025), see [Bibliography](#bibliography). Changes between versions are listed in [CHANGELOG.md](https://github.com/econcz/pytmpinvi/blob/main/CHANGELOG.md).

The same estimator is available in R ([rtmpinvi](https://cran.r-project.org/package=rtmpinvi) 3.1.0, which implements the methodology of pytmpinvi 5.1.0), Julia ([TMPinvi.jl](https://github.com/econcz/TMPinvi.jl) 1.0.0, a port of rtmpinvi), MATLAB ([mtmpinvi](https://github.com/econcz/mtmpinvi) 1.1.2, which needs the Optimization Toolbox only for α < 1) and Stata ([`tmpinvi`](https://github.com/econcz/stata-tmpinvi) 2.1.0, which calls pytmpinvi). They follow the same methodology, and their READMEs and help files contain similar examples with their output (examples with random data differ by the random-number generator).

## Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [How TMPinvi Works](#how-tmpinvi-works): [The Estimator](#the-estimator), [What TMPinvi Adds](#what-tmpinvi-adds), [The Order of Operations](#the-order-of-operations), [Prior Cell Information](#prior-cell-information-ival), [Dynamic Bounds](#dynamic-bounds-ibounds), [Hooks](#pre--and-post-estimation-hooks), [Fitted Table and Completed Data](#fitted-table-and-completed-data-update-replace_value-replaced)
- [Examples](#examples):
  [1. Bounds](#1-static-programmatic-and-callable-bounds),
  [2. Hooks](#2-pre--and-post-estimation-hooks),
  [3. `replace_value`](#3-replace_value-replaced-and-update),
  [4. Reduced Models](#4-reduced-block-wise-models),
  [5. Trade Panel](#5-completing-a-panel-of-trade-matrices)
- [User Reference](#user-reference): [TMPinvi Parameters](#tmpinvi-parameters), [TMPinv Parameters](#tmpinv-parameters), [CLSP Parameters](#clsp-parameters), [Returns](#returns)
- [Warnings and Troubleshooting](#warnings-and-troubleshooting)
- [Limitations](#limitations)
- [Citing](#citing)
- [Acknowledgements](#acknowledgements) · [Bibliography](#bibliography) · [License](#license)

## Installation

```bash
pip install pytmpinvi
```

The package requires Python ≥ 3.11 (tested on Python 3.11, 3.12 and 3.13).

- **Dependencies.** numpy and [pytmpinv](https://pypi.org/project/pytmpinv/ "Tabular Matrix Problems via Pseudoinverse Estimation") ≥ 5.1.0, which installs [pyclsp](https://pypi.org/project/pyclsp/ "Convex Least Squares Programming") ≥ 5.1.0 together with scipy, cvxpy and the solvers ECOS, OSQP, SCS and CLARABEL; numpy ≥ 2.0 is the minimum of cvxpy 1.8.1.
- **NumPy on macOS.** The NumPy 2.0 and 2.1 wheels issue spurious *RuntimeWarning*s in ordinary matrix products (see the [pyclsp README](https://pypi.org/project/pyclsp/)); upgrade NumPy (2.4.6 and 2.5.5 do not issue them) if they appear.
- **Examples.** [Example 5](#5-completing-a-panel-of-trade-matrices) additionally uses pandas and statsmodels, which are not dependencies of the package (`pip install pandas statsmodels`); the Quick Start and the other examples use numpy only.

## Quick Start

A 4 × 5 table with known row and column totals, 8 known cells and 12 missing cells (*np.nan*) is completed under x ≥ 0:

```python
import numpy as np
from tmpinvi import tmpinvi

# AP (TM) 4×5 table with known row and column sums, 8 known cells (ival)
# and x ≥ 0
seed = 9
rng = np.random.default_rng(seed)

m, p = 4, 5
X_true = np.round(rng.uniform(0, 10, size=(m, p)), 1)  # non-negative X_true
X_true[rng.random((m, p)) < 0.4] = 0.0  # empty cells
ival = X_true.copy()  # prior cell information
ival[rng.random((m, p)) < 0.6] = np.nan  # missing cells (np.nan)

result = tmpinvi(
    ival=ival,  # known cells -> M, b_val
    ibounds=(0, None),  # x ≥ 0, enforced exactly
    b_row=X_true.sum(axis=1), b_col=X_true.sum(axis=0),
    update=True,  # fill the missing cells of ival
)

known = ~np.isnan(ival)
print("ival:")
print(ival)
print("result.data (ival with the missing cells filled from result.x):")
print(np.round(result.data, 4))
print("known cells:", int(known.sum()),
      " cells in Step 1 working set:", int(result.model.fixed.sum()))
print("max |result.x - ival| on the known cells:",
      f"{np.max(np.abs(result.x[known] - ival[known])):.2e}")
print("max |result.data - X_true|:",
      f"{np.max(np.abs(result.data - X_true)):.2e}")
print("status:", result.model.status["step1"], "/",
      result.model.status["final"] + ",",
      f"rho = {result.model.rho:.2e}, replaced = {int(result.replaced.sum())}")
```

Output:

```text
ival:
[[nan 2.9 6.  nan 7.2]
 [9.2 nan nan nan nan]
 [nan nan 0.1 8.3 0. ]
 [nan 0.  nan nan nan]]
result.data (ival with the missing cells filled from result.x):
[[0.  2.9 6.  7.8 7.2]
 [9.2 8.6 9.2 0.3 0. ]
 [0.  0.7 0.1 8.3 0. ]
 [0.  0.  7.1 0.  0. ]]
known cells: 8  cells in Step 1 working set: 4
max |result.x - ival| on the known cells: 9.24e-15
max |result.data - X_true|: 1.85e-14
status: converged / optimal, rho = 3.96e-14, replaced = 0
```

Look first at the status and at ρ: *'converged'* / *'optimal'* with ρ ≈ 0 means that the totals and the known cells are met within the bounds, whereas ρ > 0 would mean that they conflict and are fitted in least squares.

- **Fitted table and completed data.** The 8 known cells enter the model as least-squares rows next to the totals ([Prior Cell Information](#prior-cell-information-ival)). `result.x` is the fitted table, which reproduces the 8 observed cells here up to rounding; `result.data` is `ival` with only its 12 missing cells filled from the fit ([Fitted Table and Completed Data](#fitted-table-and-completed-data-update-replace_value-replaced)).
- **Bounds.** `ibounds=(0, None)` keeps every cell non-negative exactly (without the bounds, the minimum-norm estimate has a negative cell, −2.3978).
- **Working set.** The 4 cells reported for Step 1 are its final working set, not the zero cells: 8 fitted cells are within 10⁻¹⁰ of zero.

**Identification.** The completed table equals the simulated truth here, but the totals, the known cells and x ≥ 0 do not identify it: at rows 2 and 4 and columns 3 and 4 (counting from 1), replacing [[9.2, 0.3], [7.1, 0.0]] with [[9.5, 0.0], [6.8, 0.3]] keeps every total, known cell and bound. The estimator selects one of these tables; recovering the truth in a simulation does not show that the data determine it.

## How TMPinvi Works

### The Estimator

TMPinv treats the table as an allocation problem, AP (TM), of [Convex Least Squares Programming (CLSP)](https://pypi.org/project/pyclsp/ "Convex Least Squares Programming") and solves it in two steps:

1. **Step 1** finds the best least-squares fit of the totals and the known cells: the minimum-norm pseudoinverse solution or, with bounds on the cells, a bounded least-squares solution (bounded-variable least squares, BVLS).
2. **Step 2** (`final=True`, the default) keeps this fit and selects, among all tables that attain it, the one closest to the unbounded pseudoinverse estimate (`model.zhat0`) in a Lasso, Ridge or Elastic Net sense (α), subject to the bounds.

The properties that matter most in practice:

- **Soft rows, exact bounds.** The totals and the known cells are *least-squares rows*, met exactly only if they are consistent with each other and with the bounds ([Limitations](#limitations)). Bounds on the cells (non-negativity, upper limits, fixed cells) are enforced exactly in both steps.
- **ρ and `residual`.** ρ (`model.rho`) is the smallest residual attainable under the bounds on the *retained* system, i.e. after the singular-value cutoff `rcond`; ρ = 0 means feasibility within this numerical rank, not that the rows hold exactly. `model.residual` is the residual of the returned table on the original rows; it equals ρ up to solver accuracy unless singular values were discarded.
- **α.** All values of α attain the same ρ and only select among the equally well-fitting tables; the default α = 1 (Ridge) gives the minimum-norm one (for `Z` = I). Without active bounds (or signed slacks), Step 2 returns the Step 1 estimate for every α.
- **Working set.** `model.fixed` reports the final working set of Step 1, i.e. the cells that the active-set method fixed at a bound; it is not the set of cells at a bound ([Quick Start](#quick-start)).
- **Reduced models.** With `reduced`, the table is estimated by block-coordinate sweeps, one block at a time with the others fixed, until the change of every cell is within the tolerance of its own scale (pytmpinv's [Reduced Models](https://github.com/econcz/pytmpinv#reduced-block-wise-models)); the totals and known values are then checked (`result.check`, `result.converged`).

The canonical form, Step 2, the zero diagonal, symmetry and the reduced models are documented in [pytmpinv](https://pypi.org/project/pytmpinv/ "Tabular Matrix Problems via Pseudoinverse Estimation") and [pyclsp](https://pypi.org/project/pyclsp/ "Convex Least Squares Programming").

### What TMPinvi Adds

`tmpinvi()` estimates the same model as `tmpinv()` (row and column totals, optional known values, bounds, a zero diagonal, symmetry or reduced blocks) and adds four options for interactive and repeated use:

- **Prior cell information** (`ival`): an m × p matrix of known cell values with *np.nan* for the missing cells, instead of a model matrix `M` and a vector `b_val` ([details](#prior-cell-information-ival)).
- **Dynamic bounds** (`ibounds`): bounds computed from the data, modified in place by `preestimation()` or supplied as a function `ibounds(ival)` ([details](#dynamic-bounds-ibounds)).
- **Hooks** (`preestimation`, `postestimation`): functions called before and after the estimation ([details](#pre--and-post-estimation-hooks)).
- **Updating** (`update`): `ival` with its missing cells filled by the estimate, returned as `result.data` ([details](#fitted-table-and-completed-data-update-replace_value-replaced)).

All other arguments (`b_row`, `b_col`, `S`, `i`, `j`, `zero_diagonal`, `reduced`, `sweep_limit`, `symmetric`, `replace_value`, `tolerance`, `iteration_limit`, `cond_tolerance`) are passed to `tmpinv()`, and the options of CLSP (`r`, `Z`, `rcond`, `final`, `alpha`, `scale`, `slack_sign`, solver arguments) are passed on by `tmpinv()` to `CLSP.solve()`.

### The Order of Operations

A call of `tmpinvi()` performs the following steps:

1. `ival` is converted to a float64 array and checked (see [`ival`](#tmpinvi-parameters)); if it is supplied, `M` and `b_val` in the keyword arguments are discarded, and if `ibounds` is supplied, `bounds` is discarded.
2. `preestimation(ival)` is called; changes it makes to `ival` in place are used in the following steps.
3. The known cells of `ival` (row-major) become model rows: `M` is the corresponding row subset of the identity matrix and `b_val` their values (no model rows if all cells are missing).
4. A callable `ibounds` is called as `ibounds(ival)`, and its return value is used as the bounds.
5. `tmpinv(bounds=ibounds, M=M, b_val=b_val, **kwargs)` builds and solves the CLSP problem(s) and applies `symmetric` and `replace_value`.
6. `postestimation(model)` is called with the fit of the full model, or `postestimation(model_i, i)` for each block fit of the last sweep.
7. `result.data` is `ival` with the missing cells filled from `result.x` (`update=True`), or `result.x`.

### Prior Cell Information (`ival`)

The known cells of `ival` are model rows of CLSP, i.e. least-squares rows like the totals:

- **Consistent known cells** (with the totals and the bounds) are reproduced up to rounding ([Quick Start](#quick-start)), unless a cutoff `rcond` discards a direction needed to reproduce them (then ρ > 0, although a table meeting them exists).
- **Inconsistent known cells** are traded off against the totals (Example 1).
- **Exact values.** To impose a known value exactly, fix the cell through its bounds, low = high, e.g. with a callable `ibounds` that returns `(v, v)` for the known cells (Example 1 (c)).
- **Reduced model.** The known cells are mapped to the blocks (`M` is a row subset of the identity matrix, as required by `tmpinv()`) and fitted together with the totals by the block sweeps.

### Dynamic Bounds (`ibounds`)

`ibounds` accepts every form of `tmpinv(bounds=...)`: a single pair `(low, high)` for all cells, a list or tuple of one pair or of m·p pairs (row-major) or an array of shape (m·p, 2).

- *None*, *np.nan* and ±*np.inf* denote an unbounded side, so that the columns of a data frame with missing bounds can be passed directly (`np.column_stack([lb, ub])`, Example 5); low = high fixes a cell.
- The bounds are enforced exactly in both steps, also in the reduced model; malformed bounds raise a *TMPinvInputError*.

"Dynamic" bounds can be supplied in three ways (Example 1):

- **static**: a pair, list or array computed before the call, e.g. from a regression (Example 5);
- **programmatic**: a mutable object (e.g. a list) that `preestimation(ival)` fills or modifies in place;
- **callable**: a function `ibounds(ival)` that returns the bounds; it is called after `preestimation()` and receives the same `ival` (*None* if no `ival` is supplied). A return value of *None* leaves the cells unbounded.

### Pre- and Post-Estimation Hooks

`preestimation(ival)` is called once before the estimation, and `postestimation(model)` after it with the fitted CLSP object (`result.model`), or `postestimation(model_i, i)` for each block `i` of a reduced model (the block fits of the last sweep). The return values are ignored.

The CLSP object exposes the outcome of the fit, so that a postestimation hook can log or check every fit (Example 2):

- `model.status` (`"step1"`, `"final"`, `"solver"`, …), `model.rho` and `model.residual` (see [The Estimator](#the-estimator));
- `model.fixed`, the components in the final working set of Step 1, i.e. fixed at a bound;
- `model.zhat0`, `model.rank` and the goodness-of-fit statistics.

`model.x` is the CLSP estimate before the symmetrization and the replacement of `tmpinv()`.

### Fitted Table and Completed Data (`update`, `replace_value`, `replaced`)

- **Fitted table.** `result.x` is the fitted table: every cell comes from the fit, including the cells that were observed in `ival`.
- **Completed data.** With `update=True` and `ival` supplied, `result.data` is `ival` with only the missing entries (*np.nan*) replaced by the corresponding fitted values of `result.x`, so that the observed cells keep their observed values, even where the fit differs from them (soft rows, Example 5) or is symmetrized (Example 3). Otherwise (`update=False` or no `ival`), `result.data` is the fitted table `result.x`.

`replace_value` (*np.nan* by default; *None* keeps the estimate) applies only to

- the cells of a (full or block) model whose bounded Step 1 did not converge (`model.status["step1"]` starting with *'not converged'*) and
- the cells that violate their bounds after the symmetrization (`symmetric=True` with asymmetric bounds).

The replaced cells are reported in the boolean mask `result.replaced` (copied from the result of `tmpinv()`), and they are carried into `result.data` only where `ival` is missing (Example 3). A replaced cell in `result.data` therefore marks a missing cell that could not be estimated reliably.

## Examples

Like the Quick Start, each example is self-contained; the output shown was produced by running it with pytmpinvi 5.0.1, pytmpinv 5.0.1 and pyclsp 5.0.1 (numpy 64-bit floats; the last digits of solver-dependent values may differ across platforms and solver versions).

### 1. Static, Programmatic and Callable Bounds

The three ways of supplying `ibounds` ([Dynamic Bounds](#dynamic-bounds-ibounds)), applied to a prior for the first row that is inconsistent with the totals.

```python
import numpy as np
from tmpinvi import tmpinvi

# AP (TM) 4×4 table with known totals and a noisy prior for the first row
# (ival): static, programmatic and callable bounds (ibounds)

seed = 3
rng = np.random.default_rng(seed)

m, p = 4, 4
X_true = np.round(rng.uniform(1, 9, size=(m, p)), 1)  # positive X_true
ival = np.full((m, p), np.nan)
# noisy prior, first row
ival[0] = np.round(X_true[0] * rng.uniform(0.7, 1.3, p), 1)
b_row = X_true.sum(axis=1)  # row sums (length m)
b_col = X_true.sum(axis=0)  # column sums (length p)
known = ~np.isnan(ival)
print("first row: true =", X_true[0], "prior =", ival[0],
      "b_row[0] =", round(b_row[0], 1), "sum(prior) =", round(ival[0].sum(), 1))

def report(label, result):
    print(f"{label}: rho = {result.model.rho:.4f}, "
          f"fixed = {int(result.model.fixed.sum())}")
    print("    first row:", np.round(result.x[0], 4),
          " row sums - b_row:", np.round(result.x.sum(axis=1) - b_row, 4))

# (a) static bounds: an (m * p, 2) array, np.nan = unbounded side
lohi = np.column_stack([np.zeros(m * p), np.full(m * p, np.nan)])
res_a = tmpinvi(ival=ival, ibounds=lohi, b_row=b_row, b_col=b_col)
report("(a) static, x ≥ 0             ", res_a)

# (b) programmatic bounds: a list filled in place by preestimation(ival)
bounds = []
def build_bounds(ival):
    bounds[:] = [(0, None) if np.isnan(v) else (0.99 * v, 1.01 * v)
                 for v in ival.ravel()]  # prior ± 1%
res_b = tmpinvi(ival=ival, ibounds=bounds, preestimation=build_bounds,
                b_row=b_row, b_col=b_col)
report("(b) list, prior ± 1%          ", res_b)

# (c) callable bounds: ibounds(ival) is called after preestimation()
res_c = tmpinvi(ival=ival,
                ibounds=lambda v: [(0, None) if np.isnan(x) else (x, x)
                                   for x in v.ravel()],  # prior cells fixed
                b_row=b_row, b_col=b_col)
report("(c) callable, prior cells fixed", res_c)
print("    prior cells reproduced exactly:",
      bool(np.all(res_c.x[known] == ival[known])))
```

Output:

```text
first row: true = [1.7 2.9 7.4 5.7] prior = [1.5 3.2 8.3 5. ] b_row[0] = 17.7 sum(prior) = 18.0
(a) static, x ≥ 0             : rho = 0.1359, fixed = 0
    first row: [1.4385 3.1385 8.2385 4.9385]  row sums - b_row: [ 0.0538 -0.0077 -0.0077 -0.0077]
(b) list, prior ± 1%          : rho = 0.1646, fixed = 4
    first row: [1.485 3.168 8.217 4.95 ]  row sums - b_row: [ 0.12   -0.0171 -0.0171 -0.0171]
(c) callable, prior cells fixed: rho = 0.3207, fixed = 4
    first row: [1.5 3.2 8.3 5. ]  row sums - b_row: [ 0.3    -0.0429 -0.0429 -0.0429]
    prior cells reproduced exactly: True
```

The prior values of the first row sum to 18.0, whereas the row total is 17.7, so that the known values and the totals are inconsistent.

- **(a)** With x ≥ 0 only (an array with *np.nan* upper bounds), the prior cells are least-squares rows like the totals and are traded off against them (ρ = 0.1359).
- **(b)** The list `bounds` is filled in place by `preestimation()` with a band of ±1% around the prior values: the four cells end at the lower ends of their bands (`fixed` = 4), and ρ = 0.1646.
- **(c)** The callable `ibounds(ival)` fixes the prior cells through low = high: they are reproduced exactly, and the misfit is carried by the totals alone (ρ = 0.3207; the first row sum exceeds its total by 0.3).

### 2. Pre- and Post-Estimation Hooks

Hooks that log the share of missing cells and the outcome of every CLSP fit in a loop over three tables ([Hooks](#pre--and-post-estimation-hooks)).

```python
import numpy as np
from tmpinvi import tmpinvi

# Three 5×5 tables with incomplete prior information (ival), estimated in a
# loop: the hooks log the share of missing cells and the outcome of each
# CLSP fit

seed = 42
rng = np.random.default_rng(seed)
log = []

def pre(ival):  # called as preestimation(ival)
    log.append({"missing": float(np.isnan(ival).mean())})

def post(model):  # called as postestimation(model)
    log[-1].update(step1=model.status["step1"], final=model.status["final"],
                   solver=model.status["solver"], rho=model.rho,
                   residual=model.residual, fixed=int(model.fixed.sum()))

for t in range(3):
    X_true = rng.uniform(0, 5, size=(5, 5)) * (rng.random((5, 5)) > 0.3)
    ival = np.where(rng.random((5, 5)) < 0.4, X_true, np.nan)
    result = tmpinvi(ival=ival, ibounds=(0, None), preestimation=pre,
                     postestimation=post, update=True,
                     b_row=X_true.sum(axis=1),
                     # inconsistent for t > 0
                     b_col=X_true.sum(axis=0) * (1 + 0.02 * t))

for t, entry in enumerate(log):
    print(f"t = {t}: missing = {entry['missing']:.2f}, "
          f"step1 = {entry['step1']}, "
          f"final = {entry['final']} ({entry['solver']}), "
          f"rho = {entry['rho']:.4f}, "
          f"residual = {entry['residual']:.4f}, fixed = {entry['fixed']}")
s = result.summary()  # summary(display=True) prints the full report
print(f"last fit: r2_partial = {s['r2_partial']:.4f}, "
      f"nrmse = {s['nrmse']:.4f}, "
      f"nrmse_partial = {s['nrmse_partial']:.1e}")
```

Output:

```text
t = 0: missing = 0.64, step1 = converged, final = optimal (OSQP), rho = 0.0000, residual = 0.0000, fixed = 2
t = 1: missing = 0.60, step1 = converged, final = optimal (none (anchor feasible)), rho = 0.2153, residual = 0.2153, fixed = 0
t = 2: missing = 0.56, step1 = converged, final = optimal (OSQP), rho = 0.4739, residual = 0.4739, fixed = 1
last fit: r2_partial = 1.0000, nrmse = 0.0241, nrmse_partial = 2.8e-15
```

The preestimation hook records the share of missing cells of each table. The postestimation hook records the status of both steps and the solver of Step 2, ρ, the residual and the size of the final working set of Step 1 (`fixed`: cells fixed at the bound 0, not all cells at 0); *'none (anchor feasible)'* means that the unbounded anchor already satisfies the bounds, so that no solver is needed.

- The first table is consistent (ρ ≈ 0); the column totals of the second and third tables are scaled by 1.02 and 1.04, so that ρ > 0.
- `summary()` returns the configuration and the diagnostics of the last fit (`summary(display=True)` prints them): the known cells are reproduced (`r2_partial` = 1, `nrmse_partial` ≈ 0), and the misfit is carried by the totals.

### 3. `replace_value`, `replaced` and `update`

A symmetric table whose symmetrization violates an asymmetric bound, showing how `replace_value` marks the cells in `result.x` and which of them reach `result.data` ([Fitted Table and Completed Data](#fitted-table-and-completed-data-update-replace_value-replaced)).

```python
import numpy as np
from tmpinvi import tmpinvi

# AP (TM) 3×3 symmetric table with an asymmetric cell-specific bound and a
# known cell: replace_value, replaced and update

X_true = np.array([[0.0, 2.0, 1.0],
                   [2.0, 0.0, 3.0],
                   [1.0, 3.0, 0.0]])
ival = np.full((3, 3), np.nan)
ival[1, 0] = 2.0  # a known cell (x_21)
lohi = [(0, None)] * 9  # x ≥ 0
lohi[1] = (0, 0.1)  # x_12 ≤ 0.1, but not x_21
for replace_value in (np.nan, None):
    result = tmpinvi(ival=ival, ibounds=lohi, update=True, symmetric=True,
                     replace_value=replace_value,
                     b_row=X_true.sum(axis=1), b_col=X_true.sum(axis=0))
    print(f"replace_value = {replace_value}: replaced cells =",
          np.argwhere(result.replaced).tolist())
    print("result.x:")
    print(np.round(result.x, 4))
    print("result.data:")
    print(np.round(result.data, 4))
print("CLSP estimate before the symmetrization (x_12 ≤ 0.1 holds):")
print(np.round(result.model.x, 4))
```

Output:

```text
replace_value = nan: replaced cells = [[0, 1], [1, 0]]
result.x:
[[0.8933    nan 1.0567]
 [   nan 2.2267 1.7233]
 [1.0567 1.7233 1.22  ]]
result.data:
[[0.8933    nan 1.0567]
 [2.     2.2267 1.7233]
 [1.0567 1.7233 1.22  ]]
replace_value = None: replaced cells = []
result.x:
[[0.8933 1.05   1.0567]
 [1.05   2.2267 1.7233]
 [1.0567 1.7233 1.22  ]]
result.data:
[[0.8933 1.05   1.0567]
 [2.     2.2267 1.7233]
 [1.0567 1.7233 1.22  ]]
CLSP estimate before the symmetrization (x_12 ≤ 0.1 holds):
[[0.8933 0.1    2.0067]
 [2.     2.2267 0.7733]
 [0.1067 2.6733 1.22  ]]
```

The bound x_12 ≤ 0.1 holds in the CLSP estimate (`result.model.x`), but not after the symmetrization, since the mirror cell x_21 is not bounded: the average 1.05 violates the bound.

- **`replace_value=np.nan`** (the default): both cells are replaced in `result.x` and marked in `result.replaced`. In `result.data`, only the missing cell x_12 carries the replacement, while the known cell x_21 keeps its observed value 2.0 from `ival`.
- **`replace_value=None`**: the symmetric fitted table is kept in `result.x`, and `result.data` is not symmetric, since the known cell keeps its observed value.

Symmetric bounds (equal bounds for x_12 and x_21) avoid the conflict.

### 4. Reduced (Block-Wise) Models

A 12 × 12 table estimated by block sweeps with `reduced=(7, 7)`, compared with the full model.

```python
import numpy as np
from tmpinvi import tmpinvi

# AP (TM) 12×12 trade matrix with a zero diagonal and 30% of known cells (ival),
# estimated as reduced models of (7, 7), i.e. 2×2 blocks of 6×6 cells

seed = 123456789
rng = np.random.default_rng(seed)

m, p = 12, 12
X_true = np.abs(rng.normal(size=(m, p))) * (1 - np.eye(m))  # zero diagonal
ival = np.where(rng.random((m, p)) < 0.3, X_true, np.nan)  # 30% known cells

blocks = []
result = tmpinvi(
    ival=ival, ibounds=(0, None), update=True,
    postestimation=lambda model, i: blocks.append(  # called for each block i
        (i, model.x.shape, model.status["step1"], model.residual)),
    b_row=X_true.sum(axis=1), b_col=X_true.sum(axis=0),
    zero_diagonal="exact",  # x_kk = 0 via bounds
    reduced=(7, 7),  # reduced models of (7, 7)
)

# results
for i, shape, step1, residual in blocks:  # last sweep
    print(f"block {i}: shape = {shape}, step1 = {step1}, "
          f"residual = {residual:.1e}")
known = ~np.isnan(ival)
print("full:", result.full, " sweeps:", result.sweeps)
print("min(X_hat) =", result.x.min(),
      " max |diag(X_hat)| =", np.abs(np.diag(result.x)).max())
print("max |known - ival|:",
      f"{np.max(np.abs(result.x[known] - ival[known])):.2e}")
print("max |row sums - b_row|:",
      f"{np.max(np.abs(result.x.sum(axis=1) - X_true.sum(axis=1))):.1e}")
print("summary(i=0):", {k: result.summary(i=0)[k] for k in ("n_fixed", "rank")})

full = tmpinvi(ival=ival, ibounds=(0, None), zero_diagonal="exact",
               b_row=X_true.sum(axis=1), b_col=X_true.sum(axis=0))
print("full model: max |row sums - b_row| =",
      f"{np.max(np.abs(full.x.sum(axis=1) - X_true.sum(axis=1))):.1e}")
print("max |X_hat - X_full|:", f"{np.max(np.abs(result.x - full.x)):.4f}")
```

Output:

```text
block 0: shape = (6, 6), step1 = converged, residual = 4.4e-14
block 1: shape = (6, 6), step1 = converged, residual = 4.7e-14
block 2: shape = (6, 6), step1 = converged, residual = 2.4e-14
block 3: shape = (6, 6), step1 = converged, residual = 3.2e-14
full: False  sweeps: 3
min(X_hat) = 0.0  max |diag(X_hat)| = 0.0
max |known - ival|: 3.55e-15
max |row sums - b_row|: 1.8e-14
summary(i=0): {'n_fixed': 6, 'rank': 23}
full model: max |row sums - b_row| = 2.5e-14
max |X_hat - X_full|: 0.4828
```

The 12 × 12 table is estimated as 4 blocks of 6 × 6 cells by block-coordinate sweeps ([The Estimator](#the-estimator)), here in 3 sweeps (`result.sweeps`). The postestimation hook is called once for each block model of the last sweep, with its index.

- Every block fit converged with a residual below 10⁻¹³, the bounds (x ≥ 0 and the exact zero diagonal) hold and both the known cells of `ival` and the totals are reproduced; `summary(i=0)` returns the summary of the first block.
- The estimate is a least-squares fit of the full problem, but not the minimum-norm one selected by the full model, so that it differs from the full-model estimate (here, by up to 0.48 per cell).

Use the reduced model when the full model is too large (see [Limitations](#limitations)).

### 5. Completing a Panel of Trade Matrices

A panel of ten 5 × 5 export matrices with a zero diagonal, about half of whose cells are observed, is completed year by year from the exports (`EX`, row totals), the imports (`IM`, column totals), the observed cells and regression-based upper bounds, in two passes. The example requires pandas and statsmodels.

```python
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm
from tmpinvi import tmpinvi

# Reproducibility
rng = np.random.default_rng(123456789)

iso2 = ["CN", "DE", "JP", "NL", "US"]
T = 10
year = np.arange(2016, 2016 + T)
m = len(iso2)

# Panel-like data frame: one row per year and exporter
df = pd.MultiIndex.from_product([year, iso2],
                                names=["year", "iso2"]).to_frame(index=False)
df = df.sort_values(["year", "iso2"]).reset_index(drop=True)
ex_cols = [f"EX_{c}" for c in iso2]
for nm in ex_cols + ["EX", "IM"]:
    df[nm] = np.nan

# True transaction matrices (zero diagonal) and incomplete observations
X_true = {}
for t, y in enumerate(year, start=1):
    scale = 1000.0 * (1.05 ** (t - 1))
    X = rng.uniform(0.0, scale, size=(m, m))
    np.fill_diagonal(X, 0.0)
    X_true[y] = X.copy()
    rows = df["year"].eq(y)
    df.loc[rows, "EX"] = X.sum(axis=1)
    df.loc[rows, "IM"] = X.sum(axis=0)
    miss = rng.uniform(size=(m, m)) > 0.5
    X_obs = X.copy()
    X_obs[miss] = np.nan
    df.loc[rows, ex_cols] = X_obs

# Upper bounds: fitted mean + 1.95996 standard errors of a linear model by
# country and year
cv = norm.ppf(0.975)
for nm in ex_cols:
    fit = smf.ols(f"{nm} ~ year * C(iso2)", data=df).fit()
    sf = fit.get_prediction(df).summary_frame(alpha=0.05)
    ub = sf["mean"].to_numpy() + cv * sf["mean_se"].to_numpy()
    ub[ub < 0.0] = np.nan  # NaN: no upper bound
    df[f"_{nm}_lb"] = 0.0
    df[f"_{nm}_ub"] = ub

lb_cols = [f"_{nm}_lb" for nm in ex_cols]
ub_cols = [f"_{nm}_ub" for nm in ex_cols]

# Two passes of completion: pass 1 fills the missing cells, pass 2 refits the
# completed tables
df_out = df.copy()
fits, x_fit = {}, {}
for step in (1, 2):
    for y in year:
        idx = df_out["year"].eq(y)
        d = df_out.loc[idx]
        lb = d[lb_cols].to_numpy(dtype=np.float64).ravel()
        ub = d[ub_cols].to_numpy(dtype=np.float64).ravel()
        fit = tmpinvi(
            ival=d[ex_cols].to_numpy(dtype=np.float64),
            ibounds=np.column_stack([lb, ub]),  # (m * m, 2), NaN = unbounded
            b_row=d["EX"].to_numpy(dtype=np.float64),
            b_col=d["IM"].to_numpy(dtype=np.float64),
            zero_diagonal="exact",  # x_kk = 0 via bounds
            alpha=1.0,
            update=True,
            postestimation=lambda model: fits.update(
                {(step, y): (model.status["step1"], model.rho)}
            ),
        )
        x_fit[step, y] = fit.x  # fitted table
        df_out.loc[idx, ex_cols] = fit.data  # completed data

# results: fitted x (pass 2) and completed data vs. the true tables,
# shape (T, m, m)
Xt = np.array([X_true[y] for y in year])
Xf = np.array([x_fit[2, y] for y in year])
Xd = df_out[ex_cols].to_numpy().reshape(T, m, m)
miss = df[ex_cols].isna().to_numpy().reshape(T, m, m)  # initially missing cells
off = np.broadcast_to(~np.eye(m, dtype=bool), miss.shape)  # off-diagonal cells

def r2(X, mask):
    e, t = X[mask], Xt[mask]
    return 1 - np.sum((t - e) ** 2) / np.sum((t - t.mean()) ** 2)

print("missing cells left in the completed data:", int(np.isnan(Xd).sum()))
for name, X in (("fitted x", Xf), ("completed data", Xd)):
    print(f"{name}: max |row sums - EX| = "
          f"{np.abs(X.sum(axis=2) - Xt.sum(axis=2)).max():.2e}, "
          "max |col sums - IM| = "
          f"{np.abs(X.sum(axis=1) - Xt.sum(axis=1)).max():.2e}")
print("fitted x: min =", Xf.min(), " max |diagonal| =",
      np.abs(np.diagonal(Xf, axis1=1, axis2=2)).max())
print("step 1 status:", sorted({v[0] for v in fits.values()}))
print("rho, pass 1:", " ".join(f"{fits[1, y][1]:.1f}" for y in year))
print("max |x pass 2 - x pass 1| over all cells:",
      f"{max(np.abs(x_fit[2, y] - x_fit[1, y]).max() for y in year):.1e}")
cells = np.ones_like(miss)
print(f"R2, all {cells.sum()} cells, completed data vs. true: "
      f"{r2(Xd, cells):.4f}")
print(f"R2, all {cells.sum()} cells, fitted x vs. true: {r2(Xf, cells):.4f}")
print(f"R2, {miss.sum()} initially missing cells, "
      f"completed data (= fitted x) vs. true: {r2(Xd, miss):.4f}")
print(f"R2, {(miss & off).sum()} initially missing off-diagonal cells, "
      f"completed data vs. true: {r2(Xd, miss & off):.4f}")
```

Output:

```text
missing cells left in the completed data: 0
fitted x: max |row sums - EX| = 2.42e+02, max |col sums - IM| = 3.46e+02
completed data: max |row sums - EX| = 6.95e+02, max |col sums - IM| = 5.87e+02
fitted x: min = 0.0  max |diagonal| = 0.0
step 1 status: ['converged']
rho, pass 1: 379.4 180.9 0.0 569.6 0.0 645.3 341.0 0.0 339.1 0.0
max |x pass 2 - x pass 1| over all cells: 5.3e-12
R2, all 250 cells, completed data vs. true: 0.9050
R2, all 250 cells, fitted x vs. true: 0.8873
R2, 117 initially missing cells, completed data (= fitted x) vs. true: 0.7919
R2, 97 initially missing off-diagonal cells, completed data vs. true: 0.7067
```

**Bounds.** The upper bounds are normal-approximation upper confidence limits of the fitted mean of a linear model by country and year (the fitted mean plus 1.95996 standard errors, `norm.ppf(0.975)`; t-based limits would be somewhat wider). They bound a mean, not individual flows, and serve as illustrative assumptions; negative limits become *np.nan* (no upper bound), and the lower bounds are 0.

**Fit.** Every missing cell is filled, and the fitted tables respect the bounds and the exact zero diagonal.

- In six of the ten years, the totals, the observed cells and the bounds cannot all be met (ρ > 0, recorded by the postestimation hook): the bounds are kept, and the totals and the observed cells are fitted in least squares, so that the row and column sums deviate from `EX` and `IM`.
- The completed data deviate more, because they keep the observed values, nine of which lie above their caps (by up to 363.87).
- In pass 2, every cell is known, and the refit reproduces the pass-1 tables cell by cell (5.3e-12).

**Accuracy.** The first two R² values cover all 250 cells, observed ones included, so they do not measure the accuracy of the imputation; the completed data score higher because their observed cells are the true values. The imputation is measured over the 117 initially missing cells (0.7919), where the completed data equal the fitted x, and over the 97 initially missing off-diagonal cells (0.7067), which exclude the diagonal zeros fixed by the bounds.

## User Reference

For the details of the estimator, its configuration options and its implementation, see the [pytmpinv module](https://pypi.org/project/pytmpinv/ "Tabular Matrix Problems via Pseudoinverse Estimation") and the [pyclsp module](https://pypi.org/project/pyclsp/ "Convex Least Squares Programming"), on which TMPinvi is based, and the docstrings in `tmpinvi/tmpinvi.py`.

**Condition numbers.** For cross-platform reproducibility, all CLSP implementations use a condition number function based on the singular values above the relative cutoff `cond_tolerance`, i.e. above the absolute threshold `cond_tolerance` · σ_max. The condition numbers do not depend on `rcond`.

```python
from tmpinvi import tmpinvi
result = tmpinvi(ival, ibounds, preestimation, postestimation, update, **kwargs)
```

All arguments are best passed by keyword; positional arguments after `update` are passed to `tmpinv()`, whose first parameters are `bounds`, `replace_value`, `tolerance`, `iteration_limit` and `cond_tolerance`.

### TMPinvi Parameters

`ival` : *array_like* or *None*, default = *None*<br>
Prior information on known cell values, an m × p matrix with *np.nan* for the missing cells. If supplied and not entirely missing, `ival` is flattened (row-major) and used to construct `b_val` and the corresponding identity-subset model matrix `M` internally. The known values are least-squares rows, like the totals (see [Prior Cell Information](#prior-cell-information-ival)).
- **Missing entries** (*np.nan*, also the masked entries of an *np.ma* array, whose hidden values are not used) are ignored. If all entries of `ival` are *np.nan*, no prior information is used, and `b_val` and `M` are not passed to `tmpinv()`.
- **Overrides.** When `ival` is provided, it overrides any `b_val` or `M` arguments supplied through keyword arguments.
- **Shape.** `ival` must be 2-D and must not contain inf. If `b_row` and `b_col` are vector-like (a vector, or a matrix of one row or column, e.g. a pandas Series), it must have the shape (`len(b_row)`·`i`, `len(b_col)`·`j`); other totals are checked by `tmpinv()`.

`ibounds` : *tuple*, *list*, *np.ndarray*, *callable* or *None*, default = *None*<br>
Dynamic cell-value bounds passed to `tmpinv(bounds=...)` and enforced exactly by CLSP. The object supplied to `ibounds` may be created or modified programmatically (e.g. within `preestimation()`). See [Dynamic Bounds](#dynamic-bounds-ibounds).
- **Forms.** A single pair such as *(low, high)* is applied uniformly to all cells; a list or tuple of `m` * `p` pairs (row-major) or an array of shape (`m` * `p`, 2) specifies cell-specific bounds. *None*, *np.nan* and ±*np.inf* denote an unbounded side, and low = high fixes a cell.
- **Callable.** A callable is called as `ibounds(ival)` after `preestimation()`, and its return value is used as the bounds.
- **Overrides.** When `ibounds` is not *None*, it overrides any `bounds` argument supplied through keyword arguments.

`preestimation` : *callable* or *None*, default = *None*<br>
A function executed prior to model estimation. If supplied, it is called as `preestimation(ival)` and may perform arbitrary preparatory steps, such as constructing dynamic bounds, modifying `ival` in place or modifying objects in the calling environment. The return value is ignored.

`postestimation` : *callable* or *None*, default = *None*<br>
A function executed after model estimation. For a full model, it is called as `postestimation(model)`. For reduced (block-wise) models, it is called as `postestimation(model_i, i)` for each block index `i` (the block fits of the last sweep). The model is the fitted CLSP object (with `x`, `status`, `rho`, `residual`, `fixed`, …), before the symmetrization and the replacement of `tmpinv()`. The return value is ignored.

`update` : *bool*, default = *False*<br>
If *True* and `ival` is supplied, `result.data` is `ival` with only its missing entries (*np.nan*) replaced by the corresponding fitted values from `result.x`; the observed cells keep their observed values. If *False*, `result.data` is the fitted table `result.x`. Cells set to `replace_value` in `result.x` are carried into `result.data` only where `ival` is missing. See [Fitted Table and Completed Data](#fitted-table-and-completed-data-update-replace_value-replaced).

### TMPinv Parameters

The following keyword arguments are passed to `tmpinv()`; see the pytmpinv documentation for the details.

`b_row` : *array_like* of shape *(m,)*<br>
Right-hand side vector of row totals (of row groups if `i` > 1). Please note that both `b_row` and `b_col` must be provided, with at least 2 finite entries each.

`b_col` : *array_like* of shape *(p,)*<br>
Right-hand side vector of column totals (of column groups if `j` > 1). Please note that both `b_row` and `b_col` must be provided, with at least 2 finite entries each.

`S` : *array_like* of shape *(m + p, m + p)*, optional<br>
A diagonal sign slack (surplus) matrix with entries in *{0, ±1}* (a zero-padded subset of ±I; zero columns may be omitted):<br>
-   *0* encodes an equality row (target `b_row` or `b_col`),<br>
-  *1* encodes a ≤ row with a non-negative slack,<br>
- *–1* encodes a ≥ row with a non-negative slack.

The first `m` diagonal entries correspond to row constraints, and the remaining `p` to column constraints; with grouped totals, `S` has `len(b_row)` + `len(b_col)` rows. The conditions are imposed through slacks y ≥ 0 (`slack_sign`, *True* by default when `S` is supplied): a total with S_kk = ±1 is free on its feasible side and remains a least-squares row on its infeasible side. Please note that, in the reduced model, `S` is ignored.

`M` : *array_like* of shape *(k, m * p)*, optional<br>
A real-valued model matrix, e.g. a selection matrix for known cells, with the right-hand side `b_val` (least-squares rows). Overridden by `ival`; in the reduced model, `M` must consist of rows of an identity matrix (a cell may repeat).

`b_val` : *array_like* of shape *(k,)*<br>
Right-hand side vector of known cell values (finite). Overridden by `ival`.

`i` : *int*, default = *1*<br>
Number of rows in a row group: each entry of `b_row` is the sum of `i` consecutive rows, and the table has m = `len(b_row)` · `i` rows. Not supported in the reduced model.

`j` : *int*, default = *1*<br>
Number of columns in a column group: each entry of `b_col` is the sum of `j` consecutive columns, and the table has p = `len(b_col)` · `j` columns. Not supported in the reduced model.

`zero_diagonal` : *bool* or *'exact'*, default = *False*<br>
If *True*, adds the soft model rows x_kk = 0 for the diagonal cells (least-squares rows, traded off against the totals in an inconsistent system). If *'exact'*, sets the bounds of the diagonal cells to (0, 0), which makes them exactly zero; their bounds in `ibounds` must admit 0.

`reduced` : *tuple* of *(int, int)*, optional<br>
Dimensions of the reduced problem. If specified, the problem is estimated by block-coordinate sweeps over contiguous submatrices of the original table: each block is fitted by CLSP with the other blocks fixed (Example 4). For example, `reduced` = *(6, 6)* implies *5×5* data blocks (edge blocks may be smaller). Each dimension must be at least 3. The known cells of `ival` and the bounds are mapped to the blocks. See [Limitations](#limitations).

`sweep_limit` : *int*, default = *100*<br>
Maximum number of block sweeps in the reduced model (ignored in the full model). The sweeps stop when the change of every cell between two sweeps is at most `tolerance` times its own scale (the larger of |x_ij| and the terms of its smallest row, column or known value) plus a rounding floor, times q/(1 − q) while they contract slowly by a factor q (pytmpinv's [Reduced Models](https://github.com/econcz/pytmpinv#reduced-block-wise-models)); if this is not reached within `sweep_limit` sweeps, a *RuntimeWarning* is issued and the last table is returned (`TMPinviResult.converged` *False*). The number of sweeps performed is `TMPinviResult.sweeps`.

`symmetric` : *bool*, default = *False*<br>
If *True*, enforces symmetry of the estimated table as x = 0.5 * (x + x.T), which requires m = p. Applies to `TMPinviResult.x` only (after the sweeps in the reduced model). For symmetry of `TMPinviResult.model`, add explicit symmetry constraints to `M` in a full-model solve without `ival` (which overrides `M`) instead of using this flag.

`bounds` : *sequence* of *(low, high)*, optional<br>
Bounds on cell values, in the forms of `ibounds` (except a callable). Overridden by `ibounds` if `ibounds` is not *None*.

`replace_value` : *float* or *None*, default = *np.nan*<br>
Replacement value for the cells of a full or block model whose bounded first step did not converge (`model.status["step1"]` starting with *'not converged'*), and for the cells that violate their bounds by more than `tolerance` after the symmetrization. If *None*, no cell is replaced. The replaced cells are marked in `TMPinviResult.replaced`. See [Fitted Table and Completed Data](#fitted-table-and-completed-data-update-replace_value-replaced).

`tolerance` : *float*, default = *square root of machine epsilon*<br>
Tolerance passed to CLSP (the bound and KKT tolerances of the bounded first step, the convergence of the refinement for `r` > 1, the verification of the second step), the tolerance of the bound check of `replace_value` and the tolerances of the stopping rule and the check of the sweeps of the reduced model.

`iteration_limit` : *int*, default = *50*<br>
Maximum number of passes of the bounded first step (after which scipy's BVLS is used) and of iterations of the refinement loop (`r` > 1) in CLSP.

`slack_sign` : *bool* or *None*, default = *None*<br>
If *True*, the slacks of `S` must be ≥ 0. If *None*, *True* if `S` is supplied, *False* otherwise. Ignored in the reduced model.

`cond_tolerance` : *float* or *None*, default = *None*<br>
Singular-value cutoff for the custom condition number function. If *None*, the implementation uses an internal relative cutoff of `1e-14`.

### CLSP Parameters

The following keyword arguments are passed by `tmpinv()` to `CLSP.solve()` (of every block fit in the reduced model); see the pyclsp documentation for the details.

`r` : *int*, default = *1*<br>
Number of refinement iterations for the pseudoinverse-based estimator (used only with model rows, e.g. the known cells of `ival`). For `r` > 1, the misfit of the model rows is moved into residual slacks, which changes the estimator. In the reduced model with more than one block, only `r` = 1 is supported (an input error otherwise).

`Z` : *np.ndarray* or *None*<br>
A symmetric idempotent matrix (projector) defining the subspace for Bott–Duffin pseudoinversion. If *None*, the identity matrix is used, reducing the Bott–Duffin inverse to the Moore–Penrose case. With bounds, `Z` must be diagonal (0/1). Of use in the full model only.

`rcond` : *float*, *bool* or *None*, default = *None*<br>
Relative cutoff on the singular values of `A`·`Z`: the singular values σ ≤ `rcond`·σ_max are treated as zero in both steps (`model.rank`, `model.sv_discarded`). If *None* or *False*, the cutoff sqrt(max(`A`.shape)·eps) is applied; if *True*, a cutoff equal to `tolerance`. In the reduced model, the cutoff is applied to each block separately (see [Limitations](#limitations)).

`final` : *bool* or *None*, default = *None* (*True*)<br>
If *True*, Step 2 (the convex correction) is solved; if *False*, `x` is the Step 1 estimate.

`alpha` : *float* or *None*, default = *None*<br>
Regularization parameter (weight) of Step 2, a single value in [0, 1]:<br>
- `α = 0`: Lasso (L1 norm), solved with CLARABEL<br>
- `α = 1`: Tikhonov Regularization/Ridge (L2 norm), solved with OSQP (retried with CLARABEL if needed)<br>
- `0 < α < 1`: Elastic Net, solved with CLARABEL; its effect depends on the units of the table (e.g. thousands instead of units; see the limitations of pyclsp)<br>
If *None*, α = 1. All values of α attain the same residual ρ: α only selects among the equally well-fitting tables, and without active bounds (or signed slacks), Step 2 returns the Step 1 estimate for every α.

A *list*, *tuple* or *np.ndarray* of candidates, NaN, inf and values outside [0, 1] raise a *CLSPError* (the selection of α by NRMSE was removed in pyclsp 5.0.0; α can be chosen by cross-validation over the model rows with `result.model.cv_alpha()`).

`scale` : *bool* or *None*, default = *None* (*False*)<br>
If *True*, the columns of `A` are equilibrated in both steps (useful for totals of very different magnitudes); the minimum-norm selection is then made in the scaled variables.

`*args`, `**kwargs` : optional<br>
CVXPY arguments passed to the CVXPY solver of Step 2 (e.g. `solver="CLARABEL"` or solver tolerances).

### Returns

*TMPinviResult*

`TMPinviResult.full` : *bool*<br>
Indicates if this result comes from the full (non-reduced) model.

`TMPinviResult.model` : *CLSP* or *list* of *CLSP*<br>
A single CLSP object in the full model, or a list of CLSP objects for each reduced block in the reduced model (row-block by row-block; the fits of the last sweep). Each object exposes the CLSP results, e.g. `status`, `rho` (the smallest residual attainable under the bounds on the retained system), `residual` (the residual on the original rows), `zhat`, `zhat0`, `rank`, `fixed`, the condition numbers and the goodness-of-fit statistics, as well as the methods `corr()`, `ttest()` and `cv_alpha()`.

`TMPinviResult.x` : *np.ndarray*<br>
The fitted table of shape *(m, p)*: every cell comes from the fit, including the cells observed in `ival` (symmetrized if `symmetric=True`, with `replace_value` in the replaced cells).

`TMPinviResult.data` : *np.ndarray*<br>
Processed output matrix of shape *(m, p)*. If `update=True` and `ival` is supplied in `tmpinvi()`, `data` is `ival` with only the missing entries (*np.nan*) replaced by the fitted values from `x`, so that the observed cells keep their observed values. Otherwise, `data` is the fitted table `x`.

`TMPinviResult.replaced` : *np.ndarray*<br>
Boolean mask of shape *(m, p)* of the cells of `x` set to `replace_value` in `tmpinv()` (all *False* if none).

`TMPinviResult.sweeps` : *int* or *None*<br>
Number of block sweeps in the reduced model (*None* in the full model), copied from the result of `tmpinv()`.

`TMPinviResult.converged` : *bool* or *None*<br>
Reduced model: *True* if the sweeps met their stopping rule within `sweep_limit`, every block fit of the last sweep converged and no cell was replaced (*None* in the full model), copied from the result of `tmpinv()`. The totals and the known values are not part of it (see `check`).

`TMPinviResult.check` : *dict* or *None*<br>
Reduced model: `"change"`, the stopping criterion of the last sweep, and `"residual"`, the largest residual of a total or known value of `x`, each in units of its tolerance (≤ 1: settled, met; *nan* if a cell was replaced); *None* in the full model. Copied from the result of `tmpinv()`.

`TMPinviResult.summarize(i, display)`<br>
An alias of TMPinviResult.summary().

`TMPinviResult.summary(i, display)`<br>
Return or print a summary of the underlying CLSP result:
- `i` : *int*, default = *None*: the index of a reduced-block model in `TMPinviResult.model`, a whole number in 0..len(model)−1 (*True*, strings, lists, *np.nan* and functions raise a *TMPinviInputError*);
- `display` : *bool*, default = *False*: if *True*, prints the summary (*True*, *False*, 0 or 1, else a *TMPinviInputError*, as in pyclsp).

A fit is usable as intended if `model.status["step1"]` is *'converged'* or *'bvls fallback'* and `model.status["final"]` does not start with *'fallback'*.

## Warnings and Troubleshooting

Errors and warnings come from the three packages:

- **Input errors of `tmpinvi()`** raise a *TMPinviInputError* (`tmpinvi.tmpinvi.TMPinviInputError`, with the method `as_dict()` and the attributes `message` and `code`).
- **Invalid arguments of `tmpinv()`** (e.g. `ibounds`, `zero_diagonal`, the totals) raise a *TMPinvInputError* (`tmpinv.tmpinv.TMPinvInputError`), and **invalid arguments of CLSP** (e.g. `alpha`) a *CLSPError* (`clsp.errors.CLSPError`).
- **A numerical step** that does not reach its target issues a *RuntimeWarning* from pyclsp, and the result is still returned; the outcome is recorded in `model.status` (Example 2).

| Message | Cause and remedy |
|---|---|
| *TMPinviInputError*: ival must be a 2D numeric array. / ival must be a 2D array. / ival must not contain inf. / ival must be numeric, not a date or time (convert it to numbers explicitly). / ival must not contain itself (a cyclic list or array). / i must be a positive whole number. / j must be a positive whole number. | `ival` must be a numeric m × p matrix with *np.nan* for the missing cells (the masked entries of an *np.ma* array are missing cells as well, not their hidden values, also inside a list, a tuple or an object array: `[np.ma.array([99, 1], mask=[1, 0]), …]` used 99 as a known cell); a *datetime64* or *timedelta64* array, or a date or time at any depth, would become its days or seconds since 1970, also as an unmasked entry of a masked object array (`datetime64("1970-01-02")` was the known value 1); a masked complex array is not numeric (its imaginary part was dropped with a *ComplexWarning*); a list or object array that contains itself hit the recursion limit. With `ival`, `b_row` and `b_col`, `i` and `j` must be positive whole numbers (otherwise pytmpinv raises the same error as a *TMPinvInputError*). |
| *TMPinviInputError*: Dimensions of ival and the table (b_row, b_col, i, j) do not match. / Dimensions of ival and result.x do not match. | `ival` must have the shape (`len(b_row)`·`i`, `len(b_col)`·`j`). |
| *TMPinviInputError*: preestimation must be callable. / postestimation must be callable. | A hook that is not a function. |
| *TMPinviInputError*: preestimation must accept one argument (ival). / ibounds must accept one argument (ival). / postestimation must accept one argument (model). / postestimation must accept two arguments (model, i) in the reduced model. | A hook (or a callable `ibounds`) that cannot be called with its arguments, e.g. `preestimation=lambda: None`; it is checked with `inspect.signature()` before the estimation (a *TypeError* was raised inside `tmpinvi()`, for `postestimation` after the estimation). A hook whose signature cannot be read is not checked, and an error raised inside a hook is passed on unchanged. |
| *TMPinviInputError*: Reduced model: please supply the block index using i=#. / i must be in 0..*n*−1 for reduced model. / display must be True or False. | `summary()` of a reduced model without or with an invalid block index (not a whole number in range, e.g. *True*, *"0"*, *np.nan* or a function), or a `display` that is not *True*, *False*, 0 or 1. |
| *TMPinvInputError*: Bounds length … does not match number of variables …. / bounds must be None, a (low, high) pair, or a sequence of (low, high) pairs. / bounds must satisfy low ≤ high. / bounds must be real, not complex. | Malformed `ibounds` (or return value of a callable `ibounds`): the number of pairs must be 1 or `m`·`p`. |
| *TMPinvInputError*: zero_diagonal must be True, False or 'exact'. / zero_diagonal='exact' requires bounds that admit 0 on the diagonal. | Invalid `zero_diagonal`, or bounds of a diagonal cell that exclude 0. |
| *TMPinvInputError*: Both b_row and b_col must be provided. / Minimum length for b_row and b_col is 2. / b_row and b_col must not contain inf or NaN. | Missing, too short or non-finite totals. |
| *TMPinvInputError*: b_row must be a vector (or a matrix of one row or column), got shape …. / i and j are too large: the table would have more than … cells. | Totals of more than one dimension (a 2 × 2 × 2 array was flattened into 8 row totals), or `i`, `j` for which the cells of the table cannot be indexed (e.g. `i=1e300`, an *OverflowError* before); with `ival`, the dimension check of `ival` comes first. |
| *TMPinvInputError*: reduced must be a pair of whole numbers (rows, columns), each ≥ 3. / Each reduced block must be at least (3, 3) …. / Grouped totals (i, j > 1) are not supported in the reduced model. / r > 1 (the residual-sign refinement) is not supported in the reduced model with more than one block; …. / M must consist of rows of the identity matrix in the reduced model. / sweep_limit must be a positive whole number. | Unsupported reduced-model inputs; `sweep_limit` is checked in the reduced model only (a function, *nan* or *inf* raised a *TypeError*, *ValueError* or *OverflowError* there, and 1.9 gave 1). |
| *TMPinvInputError*: S must have … rows. / S must be a zero-padded subset of ±I. / symmetric=True requires a square matrix (m == p). | Invalid `S` or `symmetric=True` for a non-square table; an `S` without columns (e.g. `np.empty((4, 0))`, which raised NumPy's *ValueError*) is `S=None`. |
| *TMPinvInputError*: b_row must not contain masked (missing) values. / b_row must be numeric, not a date or time (convert it to numbers explicitly). (likewise `b_col`) | An *np.ma* array with masked entries, whose hidden values would be used as totals, or a *datetime64* / *timedelta64* array (days or seconds since 1970), also inside a list, a tuple or an object array. A total that contains itself (a cyclic list or object array, walked forever before) signals "b_row must not contain itself (a cyclic list or array)." |
| *TMPinviInputError*: ival could not be converted to a numeric array (…). / *TMPinvInputError*: b_row could not be converted to a numeric array (…). | A conversion method of `ival` or of a total (e.g. `__array__`) raised an exception, which is the cause (`__cause__`) of the error (its *RuntimeError* was raised before; with `ival`, a scalar or such a total raised a *TypeError* in `len()`). |
| *CLSPError*: solver must be None or the name of a CVXPY solver (a string). / tolerance must be a finite positive number. | A `solver` that is not one string (a list or an array of names raised NumPy's *ValueError*), or an invalid `tolerance`; `tolerance=None` is the default (it raised a *TypeError* in pytmpinv). |
| *CLSPError*: alpha must be a single value in [0, 1] …. | A list, tuple or array of α, or an invalid α. |
| *UserWarning*: User-provided S is ignored in the reduced model. | `S` together with `reduced`. |
| *RuntimeWarning*: Reduced model: the block sweeps did not converge in … sweeps (largest change of a cell … times its tolerance…); increase sweep_limit. | The last table is returned (`converged` *False*); it may not reproduce the totals. Increase `sweep_limit` or use larger blocks. |
| *RuntimeWarning*: Reduced model: after … sweeps, a total or known value of the table is unmet by … times its tolerance, although the row and column totals agree (…); compare with the full model. | Known cells of `ival` or bounds that conflict with the totals, or sweeps that stopped far from the fit (`check`). Compare with the full model (`reduced=None`), whose least-squares fit shows whether the data conflict. |
| *RuntimeWarning*: Bounded least-squares active set did not converge (…); using scipy BVLS | The result is a verified bounded least-squares solution (`status["step1"]` = *'bvls fallback'*); usually nothing to do. |
| *RuntimeWarning*: Bounded least-squares active set did not converge (…); the last feasible estimate is kept | Not a verified least-squares solution: the cells of this (block) model are set to `replace_value` (`result.replaced`). Try `scale=True`, a larger `iteration_limit` or a larger `rcond`. |
| *RuntimeWarning*: Step 2 failed (…); falling back to zhat | The Step 1 estimate (a bounded least-squares solution) is returned; try `scale=True` or another solver (`solver="CLARABEL"`). |

## Limitations

TMPinvi inherits the limitations of pytmpinv and pyclsp:

- **Soft totals and known values.** The totals, the known cells of `ival` and the rows of `zero_diagonal=True` are least-squares rows: in an inconsistent system, they are traded off against each other. Individual rows may still be met exactly (Examples 1, 2 and 5). Exact restrictions are available only as bounds (non-negativity, upper limits, fixed cells via low = high, `zero_diagonal="exact"`); a hard-constraint mode is not implemented in CLSP, and `S` with signed slacks makes a total an inequality only on its feasible side.
- **Reduced model: convergence.** With `r` = 1, the sweeps of a reduced model converge toward a least-squares fit of the full problem if every block keeps the nonzero singular directions needed for its least-squares update (as with the default cutoff). The fit reached is not necessarily the minimum-norm (Step 2) solution of the full model, so that the estimate differs from the full-model estimate when the least-squares solution is not unique (Example 4). The convergence is linear and can be slow (one CLSP fit per block and sweep): the stopping rule allows for a slow contraction, a sweep limit reached issues a *RuntimeWarning*, and a total or known cell left unmet although the totals agree issues another (`check`).
- **Reduced model: restrictions.** `M` (i.e. the known cells of `ival`) must select cells; `r` > 1 (with more than one block), `S` and grouped totals (`i`, `j` > 1) are not supported; `result.model` holds the block fits of the last sweep only.
- **Blockwise rank cutoffs.** A cutoff `rcond` is applied to the singular values of each block separately, not of the full design, so that the sweeps then fit another objective than the full model with the same cutoff, and the result depends on the partition. A 4 × 4 table with unit totals, a known unit diagonal and x ≥ 0 shows this:
  - with `rcond=0.4`, `reduced=(3,3)` gave 0.6213 on the diagonal (and a larger residual on the truncated full design than the full model), `reduced=(3,5)` recovered the identity and `reduced=(4,4)` gave 0.4130 on three diagonal cells;
  - with the default cutoff, the identity is recovered.
- **Units.** The tolerances of the sweeps scale with the cells, the totals and the known values, so that the units of the table hardly change the number of sweeps of a reduced model. For 0 < α < 1, the Elastic Net estimate of Step 2 depends on the units (in the full model as well, since its L1 and L2 terms scale differently).
- **Symmetrization after the fit.** `symmetric=True` averages the estimate with its transpose after the fit: asymmetric bounds can then be violated (the cells are set to `replace_value`, Example 3), and known cells are preserved only if their mirror cells are known with the same values.
- **Step 2 needs active bounds.** Without bounds (and signed slacks), Step 2 returns the Step 1 estimate for every α.
- **Heuristic diagnostics.** The t-tests, the sensitivity bands and the correlogram of pyclsp (`model.ttest()`, `model.corr()`, the bands in `summary()`) are heuristic diagnostics without statistical coverage (see the pyclsp documentation).
- **Hooks are not sandboxed.** `preestimation()`, a callable `ibounds` and `postestimation()` run arbitrary user code; changes made by `preestimation()` to `ival` in place also change the caller's array if it is a float64 array.
- **Dense matrices.** All matrices are dense NumPy arrays, and the number of unknowns is m·p: the canonical matrix of a full model has (m + p + k) × m·p entries, and pyclsp computes its SVD and stores a (m·p) × (m·p) projector `Z`. Larger tables require the reduced model or another method.
  - The pyclsp documentation reports about 0.3 s and 20 MB for a 40 × 40 table and 4 s and 328 MB for an 80 × 80 table (`bounds=(0, None)`).
  - In an external stress test (peak process memory, one run each), the full model used about 0.9 GB for a 64 × 64 table and exceeded 1 GB at 128 × 128, while the reduced model completed 128 × 128 in about 140 MB.

## Citing

If you use TMPinvi in your work, please cite the method:

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

and the version of the package you used (`tmpinvi.__version__`):

pytmpinvi, version 5.1.0: Interactive Tabular Matrix Problems via Pseudoinverse Estimation [Python package]. [https://github.com/econcz/pytmpinvi](https://github.com/econcz/pytmpinvi)

```bibtex
@article{bolotov2025clsp,
  author  = {Bolotov, I.},
  title   = {{CLSP}: Linear Algebra Foundations of a Modular Two-Step Convex
             Optimization-Based Estimator for Ill-Posed Problems},
  journal = {Mathematics},
  year    = {2025},
  volume  = {13},
  number  = {21},
  pages   = {3476},
  doi     = {10.3390/math13213476}
}

@software{pytmpinvi,
  title   = {pytmpinvi: Interactive Tabular Matrix Problems via Pseudoinverse
             Estimation},
  version = {5.1.0},
  url     = {https://github.com/econcz/pytmpinvi}
}
```

## Acknowledgements

The preparation of versions 5.0.0, 5.0.1 and 5.1.0 — code changes, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

## Bibliography
Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

## License

MIT License — see the [LICENSE](https://github.com/econcz/pytmpinvi/blob/main/LICENSE) file.
