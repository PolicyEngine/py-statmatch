# Methodology

This page documents the statistical methods implemented in py-statmatch and how we validate our implementation against R's StatMatch package.

## R Validation Approach

py-statmatch's core functions follow R's StatMatch, with the differences
listed below.

### Hot decks: tested in CI against recorded R output

`tests/test_r_parity.py` runs the hot decks on 24 random cases and compares them
with what StatMatch 1.4.3 returned for the same data. Half the cases have many
tied distances. R's output is stored in `tests/data/r_statmatch/`, so the test
needs no R installation. With and without donation classes, it checks:

- `nnd_hotdeck` with Manhattan, Euclidean, minimax, cosine and Mahalanobis
  distance: the distances, the number of tied donors, and the donor where only
  one is nearest;
- constrained `nnd_hotdeck` with the same distances: the total distance, against
  R's lpSolve route;
- `rand_hotdeck` with each `cut_don` rule: the number of donors it draws from,
  and the distance statistics;
- `rank_nnd_hotdeck`, with and without weights: the distances and tie counts;
- `create_fused`: the donated values.

Distances match to a relative 1e-9. Where R draws a donor at random, the donor
itself can't be compared. Rounding can split ties under cosine and Mahalanobis
distance, and not always the same ones in R. For those two, the test counts the
donors within 1e-9 of the nearest instead, and compares donors where only one is
that close. `nnd_hotdeck` must count exactly those as tied under Mahalanobis
distance, and no more than those under cosine. R stops where a donation class has
too few records for Mahalanobis distance, so those classes aren't compared.

To record R's output again, run `make_cases.py` and `run_statmatch.R` in that
folder.

### Other functions: not verified in CI

Another 40 tests, named `*against_r*`, call R through rpy2. They cover functions
such as the Frechet bounds, and CI skips them because it doesn't install rpy2. On
14 December 2026, run locally with rpy2 3.5.17, R 4.3.0 and StatMatch 1.4.1, 19
passed and 21 failed, mostly on rpy2 conversion errors in the tests themselves.
Until they pass, treat agreement with R outside the hot decks as unverified.

```bash
# Needs R, its StatMatch package, and rpy2
pytest tests/ -k "against_r" -v
```

### Handling ties

When several donors are at the same smallest distance from a recipient, R's
`NND.hotdeck` draws one of them at random. `nnd_hotdeck` does the same by
default (`tie_break="random"`), weighting the draw by `don_weights` when they
are given, and `random_state` makes it reproducible. `tie_break="first"`
takes the first tied donor, as py-statmatch 0.1.0 did.

The rule matters when the matching variables are discrete. A recipient then
often has many donors at the smallest distance. Taking the first one reuses a
few donors for every recipient and narrows the donated distribution. In one
example, 300 recipients matched over 3 groups of 100 tied donors: R used 192
distinct donors, and the first-donor rule used 3.

Under Mahalanobis distance, donors count as tied when their distances differ by
no more than rounding error can explain. That is a relative difference of about
2e-15 for each matching variable, and more when variables are nearly collinear.
Without this margin, rounding would split true ties; with it, donors whose
distances truly differ by less than that also count as tied.

Under cosine distance, as in R, rounding can split a tie: two donors in the same
direction may come out a hair apart.

R and Python draw from different random number generators. Under random ties
they choose different donors, at the same distance.

## Differences from R's StatMatch

These are the known differences in the hot-deck functions, found by reading R's
source and by running both on the same data.

| Behaviour | R's StatMatch (1.4.3) | py-statmatch 0.2.0 |
|---|---|---|
| `nnd_hotdeck` default distance | Manhattan | Euclidean (`dist_fun="manhattan"` for R's) |
| Ties in `nnd_hotdeck` | Random draw | Random draw (`tie_break="random"`), weighted by `don_weights` when given |
| Standardizing matching variables | Never, for Euclidean or Manhattan | Never by default. `standardize=True` always does, weighted by `rec_weights` and `don_weights`; `"if_weighted"` does when either varies |
| Survey weights in `nnd_hotdeck` | None | Weight the draw among tied donors, and the scaling when standardizing. Constrained matching draws nothing, so there they matter only for scaling, or for the small penalty of `tie_break="first"` |
| Constrained matching, `k` | Honoured with lpSolve; the Hungarian route uses each donor once | Honoured by both names. `"hungarian"` and `"lpsolve"` run the same SciPy assignment solver |
| Missing matching values, several matching variables | Manhattan and Euclidean distance skip the missing variables and scale up the rest, so the record can still match | `nnd_hotdeck` fills with pooled column means and warns. `rand_hotdeck` leaves the donor out, and stops if a recipient has no other |
| Missing matching values, one matching variable | `RANDwNND.hotdeck` leaves the donor out, but stops when a rule that takes a set number of donors (`"rot"`, `"span"` or `"exact"`) runs out of defined distances. `NND.hotdeck` returns no donor for any recipient that has a missing distance, and stops if all are missing | As above. `rand_hotdeck` draws from the donors that remain. As in R, `"rot"` and `"span"` still count the donors left out when they set how many to take |
| Mahalanobis distance with a constant variable | Stops | Leaves the variable out: it adds nothing to any distance |
| Mahalanobis distance with collinear variables | Stops when the covariance matrix is singular to double precision, which very different units can also cause. Just short of that, distances lose digits | Stops when the variables, once scaled, are collinear to about 8 digits. Units don't matter, and distances keep more digits near that point, because they come from the data's singular value decomposition instead of the covariance matrix |
| Output order with donation classes | Grouped by class | Original recipient order |
| `noad` in `nnd_hotdeck` | Number of donors at the smallest distance | Same (`noad`); `noad.index` holds the donor positions |
| `sd` in `rand_hotdeck`'s `sum.dist` | Sample standard deviation | Population standard deviation |
| `k` beyond the number of donors in `rand_hotdeck` | Stops with `cut.don="exact"`, or with a `"span"` above 1 | Uses every donor |
| `k` that isn't a whole number, with `cut.don="exact"` | Rounded down, and stops below 1 | Stops |
| Negative `k.dist` in `rand_hotdeck` | Warns and returns no donor | Stops |
| Ties in `rank_nnd_hotdeck` | Random draw | The i-th recipient takes tied donor i modulo their number |
| Large weights in `rank_nnd_hotdeck` | Added up and compared in double precision, so weights below about 1e-16 of the total can leave donors tied | Whole-number weights stored as integers, text or `Decimal` are added up exactly. Shares of the total are compared in double precision, with the same limit |
| Constrained `rank_nnd_hotdeck` with more recipients than donors | Allowed with lpSolve, reusing donors | Stops |
| A `z_vars` name that the recipients already have, in `create_fused` | Both columns are kept, under the same name | The donated values replace the recipients'. Two donated variables under one name are an error |
| Unmatched recipients in `create_fused` | Missing | Missing; integer and boolean variables become pandas' nullable types, so large integers stay exact |

### Reproducing py-statmatch 0.1.0

`nnd_hotdeck(..., tie_break="first", standardize="if_weighted")` reproduces
0.1.0, which standardized the matching variables only when some weight
differed from the others. These calls are the exceptions:

- **With `don_class`.** 0.1.0 matched each recipient on its own, so it ignored
  the cap `k`, and it standardized each recipient's class separately.
- **With `constr_alg` but no `k`.** 0.1.0 ignored `constr_alg` and matched
  without constraints. `k` now defaults to 1.
- **With `w_don`, `w_rec` or `cut_don`.** 0.1.0 ignored all three. The weights
  now act as `don_weights` and `rec_weights`, and `cut_don` raises an error.
- **With Mahalanobis distance.** 0.1.0 added 1e-6 to each variable's variance,
  which distorted distances when a variable's units were small. It also failed
  on a single matching variable, and accepted collinear ones.
- **With missing values in columns narrower than float64**, such as float32 or
  float16. 0.1.0 computed the column means in the narrower type.
- **With a matching variable that is missing in every record.** This now raises
  an error. 0.1.0 left the distance undefined, or ignored the variable under
  minimax distance.
- **With cosine distance and an all-zero record.** 0.1.0 left the distance
  undefined, and could choose a donor at it.
- **With infinite values, or values so large or small that their squares
  overflow or vanish** (beyond about 1e120 or 1e-120, either as given or once
  standardized). 0.1.0 could choose a donor at an infinite or undefined distance,
  treat donors as tied that aren't, or lose digits of the distance.
- **With an unknown `dist_fun` or `constr_alg`, empty `match_vars`, or weights
  that are negative or not finite.** These now raise errors. 0.1.0 used Euclidean
  distance or a greedy match without saying so.

Some calls that made 0.1.0 raise an error also work now, such as matching on
boolean and numeric variables together.

Outside these cases, the two versions give the same donors and distances. Random
calls over ten column types, compared with 0.1.0 on one macOS machine, found no
other exception. `tests/test_nnd_hotdeck_legacy.py` checks 36 recorded cases in
CI, and records what 0.1.0 did in most of the exceptions.

**Constrained donors can differ between platforms**, in either version, when
weights vary and many records are identical. Many assignments then share the
least total distance, and rounding in the standardized distances decides which
one the solver returns. On Linux CI, three of the 36 recorded cases came back
with other donors at the same total distance. All three were discrete data with
unequal weights. On macOS, changing each distance by one unit in the last place
also moved donors in those cases and left the total unchanged.

## Statistical Matching Theory

### Overview

Statistical matching (also known as data fusion) combines information from multiple datasets that share common variables (X) but have different unique variables (Y and Z). The goal is to create a synthetic dataset containing all variables.

```
Dataset A: [X, Y]     →     Fused: [X, Y, Z]
Dataset B: [X, Z]     →
```

### Conditional Independence Assumption (CIA)

The fundamental assumption in statistical matching is:

> **Y and Z are independent given X**

This means that once we control for the common variables X, knowing Y provides no additional information about Z (and vice versa).

### Frechet Bounds

When CIA doesn't hold, we can compute bounds on the joint distribution P(Y, Z | X) using marginal information:

- **Lower bound**: Maximum possible negative dependence
- **Upper bound**: Maximum possible positive dependence

The `frechet_bounds_cat` function computes these bounds for categorical variables.

## Hot Deck Matching Methods

### Nearest Neighbor Distance (NND)

The `nnd_hotdeck` function finds the nearest donor for each recipient based on distance in the X space:

1. Compute pairwise distances between all recipients and donors
2. For each recipient, select the donor with minimum distance
3. Optionally apply constraints (max uses per donor)

**Distance metrics:**
- Euclidean (default)
- Manhattan (L1)
- Mahalanobis (covariance-adjusted)
- Chebyshev/Minimax (L∞)
- Cosine distance

### Random from k-Nearest (RANDwNND)

The `rand_hotdeck` function adds randomness by:

1. Finding k nearest donors for each recipient
2. Randomly selecting one from this set

This reduces bias from always picking the single nearest neighbor.

### Rank-based NND

The `rank_nnd_hotdeck` function uses ECDF (empirical cumulative distribution function) transformation:

1. Transform each variable to its rank percentile
2. Perform matching in the rank space

This provides better matching when variables have different scales or non-linear relationships.

## Constrained Matching

When donors are scarce or you want to limit reuse:

```python
from statmatch import nnd_hotdeck

result = nnd_hotdeck(
    data_rec=recipients,
    data_don=donors,
    match_vars=["age", "income"],
    k=1,  # each donor used at most once
    constr_alg="hungarian",
)
```

This finds an assignment of least total distance in which no donor is used more
than `k` times. The total is the least up to floating-point rounding.
`constr_alg="lpsolve"` is accepted for R users and runs the same solver, SciPy's
`linear_sum_assignment`.

Several assignments can share the least total distance. The solver returns one of
them, always the same one for the same data. Weights don't affect which, and a
warning says so if `don_weights` is given without `standardize`.
`tie_break="first"` restores 0.1.0's preference for higher-weight donors, which
adds up to 1e-10 to each distance.

## Distance Functions

### Gower Distance

For mixed-type data (numeric, categorical, ordinal):

```python
from statmatch import gower_dist

dist = gower_dist(data_x, data_y, kr_corr=True)
```

The Kaufman-Rousseeuw correction (`kr_corr=True`) improves handling of ordinal variables.

### Mahalanobis Distance

Accounts for variable correlations and scales:

```python
from statmatch import mahalanobis_dist

dist = mahalanobis_dist(data_x, data_y, vc=None)
```

When `vc=None`, the covariance matrix is estimated from the combined data.

## References

1. D'Orazio, M., Di Zio, M., & Scanu, M. (2006). *Statistical Matching: Theory and Practice*. John Wiley & Sons.

2. Rässler, S. (2002). *Statistical Matching: A Frequentist Theory, Practical Applications, and Alternative Bayesian Approaches*. Springer.

3. StatMatch R Package: [CRAN](https://cran.r-project.org/package=StatMatch)
