"""Implementation of NND.hotdeck (Nearest Neighbor Distance Hot Deck) matching."""

import operator
import warnings
from functools import partial
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from statmatch._ids import class_blocks
from statmatch._random import RandomState, resolve_rng

_TIE_BREAKS = ("random", "first")
_STANDARDIZE = (True, False, "if_weighted")
_CONSTR_ALGS = ("hungarian", "lpsolve")
# Variables whose smallest singular value is this small next to the largest are
# collinear. R stops at about the same point, where its covariance matrix is
# singular to double precision.
_COLLINEAR = np.sqrt(np.finfo(float).eps)
# Powers of two, about 1e120 and 1e-120, beyond which squares can overflow or
# vanish.
_EXTREME = 400
_METRICS = {
    "euclidean": "euclidean",
    "manhattan": "cityblock",
    "minimax": "chebyshev",
    "chebyshev": "chebyshev",
    "cosine": "cosine",
    "mahalanobis": "mahalanobis",
}


def nnd_hotdeck(
    data_rec: pd.DataFrame,
    data_don: pd.DataFrame,
    match_vars: List[str],
    don_class: Optional[str] = None,
    dist_fun: str = "euclidean",
    cut_don: Optional[str] = None,
    k: Optional[int] = None,
    w_don: Optional[Union[np.ndarray, List[float]]] = None,
    w_rec: Optional[Union[np.ndarray, List[float]]] = None,
    constr_alg: Optional[str] = None,
    rec_weights: Optional[Union[np.ndarray, List[float]]] = None,
    don_weights: Optional[Union[np.ndarray, List[float]]] = None,
    tie_break: str = "random",
    standardize: Union[bool, str] = False,
    random_state: RandomState = None,
) -> Dict[str, Union[np.ndarray, pd.DataFrame]]:
    """
    Implement the Nearest Neighbor Distance Hot Deck (NND.hotdeck) method.

    Each recipient is matched to the donor at the smallest distance on the
    matching variables, optionally within donation classes. With
    ``constr_alg``, recipients are instead matched together, at the least
    total distance in which no donor is used more than ``k`` times.

    Parameters
    ----------
    data_rec : pd.DataFrame
        The recipient data set.
    data_don : pd.DataFrame
        The donor data set.
    match_vars : List[str]
        List of variable names to use for matching.
    don_class : Optional[str], default=None
        Variable name defining donation classes. If specified, each class is
        matched on its own, so recipients only receive donors of their class.
        With ``constr_alg``, the cap ``k`` holds within each class.
    dist_fun : str, default="euclidean"
        Distance function: "euclidean", "manhattan", "mahalanobis",
        "minimax" (or "chebyshev") or "cosine", in any case. R's StatMatch
        defaults to Manhattan. Mahalanobis distance raises an error when the
        matching variables are collinear, as in R.
    cut_don : None
        Not implemented in ``nnd_hotdeck``; passing a value raises
        ``NotImplementedError``. ``rand_hotdeck`` implements donor cuts.
    k : Optional[int], default=None
        Maximum number of times each donor can be used, for constrained
        matching. Defaults to 1 when ``constr_alg`` is given. Ignored, with a
        warning, when ``constr_alg`` is not given.
    w_don, w_rec : deprecated
        Former names of ``don_weights`` and ``rec_weights``.
    constr_alg : Optional[str], default=None
        Algorithm for constrained matching: "hungarian" or "lpsolve", in any
        case. Both names run the same exact solver (SciPy's
        ``linear_sum_assignment``) with each donor available ``k`` times.
        (R's StatMatch honours ``k`` only with lpSolve; its Hungarian route
        uses each donor once.)
    rec_weights : Optional[Union[np.ndarray, List[float]]], default=None
        Survey weights for recipient units. Used only when the matching
        variables are standardized (see ``standardize``).
    don_weights : Optional[Union[np.ndarray, List[float]]], default=None
        Survey weights for donor units, finite and not negative. A donor is
        drawn among those at the smallest distance with probability
        proportional to its weight (as R's ``RANDwNND.hotdeck`` does with
        ``cut.don = "min"`` and ``weight.don``). Also used when the matching
        variables are standardized. With ``constr_alg`` nothing is drawn, so
        weights matter only through standardization, and a warning says so
        when they have no effect.
    tie_break : {"random", "first"}, default="random"
        How to choose among donors at the same smallest distance. "random"
        draws one, as R's ``NND.hotdeck`` does, weighted by ``don_weights``
        when given. "first" takes the first in donor order, as py-statmatch
        0.1.0 did. With ``constr_alg`` nothing is drawn, and "first" only
        restores 0.1.0's preference for higher-weight donors: it adds up to
        1e-10 to each distance, and so can pass over a donor that is closer
        by less than that.
    standardize : {False, True, "if_weighted"}, default=False
        Whether to standardize the matching variables before computing
        distances, by their pooled (recipient and donor) means and standard
        deviations, weighted by ``rec_weights`` and ``don_weights`` when
        given. ``False`` matches on the variables as given, as R's
        StatMatch does. ``"if_weighted"`` reproduces py-statmatch 0.1.0,
        which standardized only when some weight differed from the others.
    random_state : None, int, np.random.Generator or np.random.RandomState
        Source of randomness for ``tie_break="random"``. ``None`` uses
        NumPy's global generator, so ``np.random.seed`` applies.

    Returns
    -------
    Dict[str, Union[np.ndarray, pd.DataFrame]]
        Dictionary containing:
        - 'mtc.ids': DataFrame with recipient and donor index labels
        - 'noad.index': Array of donor positions (0-based) for each recipient
        - 'dist.rd': Array of distances between matched recipients and donors
        - 'noad': Number of donors at the smallest distance for each
          recipient (unconstrained matching only, as in R)

    Notes
    -----
    ``tie_break="first", standardize="if_weighted"`` reproduces py-statmatch
    0.1.0 (commit 094a242, tag ``imputation-paper-baseline``) for calls that
    0.1.0 handled as documented. "Reproducing py-statmatch 0.1.0" in
    ``docs/methodology.md`` lists the calls that differ.
    """
    # Validate inputs
    if len(match_vars) == 0:
        raise ValueError("match_vars must name at least one variable")

    if not all(var in data_rec.columns for var in match_vars):
        missing = [var for var in match_vars if var not in data_rec.columns]
        raise ValueError(f"Match variables {missing} not found in recipient data")

    if not all(var in data_don.columns for var in match_vars):
        missing = [var for var in match_vars if var not in data_don.columns]
        raise ValueError(f"Match variables {missing} not found in donor data")

    if don_class is not None and don_class not in data_rec.columns:
        raise ValueError(
            f"Donation class variable '{don_class}' not found in recipient data"
        )

    if don_class is not None and don_class not in data_don.columns:
        raise ValueError(
            f"Donation class variable '{don_class}' not found in donor data"
        )

    if cut_don is not None:
        raise NotImplementedError(
            "cut_don is not implemented in nnd_hotdeck; use rand_hotdeck for "
            "donor cuts."
        )

    if tie_break not in _TIE_BREAKS:
        raise ValueError(f"tie_break must be one of {_TIE_BREAKS}, got {tie_break!r}")

    if not (isinstance(standardize, (bool, np.bool_)) or standardize == "if_weighted"):
        raise ValueError(
            f"standardize must be one of {_STANDARDIZE}, got {standardize!r}"
        )

    if constr_alg is not None and constr_alg.lower() not in _CONSTR_ALGS:
        raise ValueError(
            f"constr_alg must be one of {_CONSTR_ALGS}, got {constr_alg!r}"
        )

    don_weights = _merge_legacy_weights(don_weights, w_don, "don_weights", "w_don")
    rec_weights = _merge_legacy_weights(rec_weights, w_rec, "rec_weights", "w_rec")

    constrained = constr_alg is not None
    if constrained:
        k = 1 if k is None else operator.index(k)
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
    if not constrained and k is not None:
        warnings.warn(
            "k is ignored without constr_alg; pass constr_alg to cap donor use.",
            UserWarning,
            stacklevel=2,
        )

    n_rec = len(data_rec)
    n_don = len(data_don)

    weighted = don_weights is not None
    rec_weights = _weight_vector(rec_weights, n_rec, "rec_weights")
    don_weights = _weight_vector(don_weights, n_don, "don_weights")

    rec_data = data_rec[match_vars].to_numpy(dtype=float)
    don_data = data_don[match_vars].to_numpy(dtype=float)
    # Leave out donors with an infinite value before anything is computed, as if
    # they had not been passed. Dropping them later would change the arrays'
    # memory order, and so how NumPy rounds means and standard deviations.
    usable = np.flatnonzero(~np.isinf(don_data).any(axis=1))
    if len(usable) < n_don:
        if not len(usable):
            raise ValueError("Every donor has an infinite matching value.")
        data_don, don_weights = data_don.iloc[usable], don_weights[usable]
        don_data = data_don[match_vars].to_numpy(dtype=float)
    rec_data, don_data = _fill_missing(rec_data, don_data)

    unusable = ~np.isfinite(rec_data).all(axis=1)
    if unusable.any():
        raise ValueError(
            f"{unusable.sum()} recipients have no donor at a defined distance: a "
            "matching variable is infinite, or missing in every record."
        )
    if not np.isfinite(don_data).all():  # filled with a mean that overflowed
        raise ValueError(
            "The mean of a matching variable, which fills its missing values, is too "
            "large to represent. Rescale the matching variables."
        )

    if _use_standardization(standardize, rec_weights, don_weights):
        with np.errstate(all="ignore"):
            rec_data, don_data = _standardize(
                rec_data, don_data, rec_weights, don_weights
            )
        if not (np.isfinite(rec_data).all() and np.isfinite(don_data).all()):
            raise ValueError(
                "The matching variables can't be standardized: every weight is zero, "
                "or a value is too far from the others to represent."
            )
    elif constrained and weighted and tie_break == "random":
        warnings.warn(
            "don_weights has no effect on constrained matching without standardize.",
            UserWarning,
            stacklevel=2,
        )

    rng = resolve_rng(random_state) if tie_break == "random" else None

    donor_indices = np.zeros(n_rec, dtype=int)
    distances = np.zeros(n_rec)
    noad = np.zeros(n_rec, dtype=int)

    for _, rec_idx, don_idx in class_blocks(data_rec, data_don, don_class):
        dist_matrix = _distance_matrix(rec_data[rec_idx], don_data[don_idx], dist_fun)
        if constrained:
            if len(rec_idx) > k * len(don_idx):
                where = "" if don_class is None else " in a donation class"
                raise ValueError(
                    f"Not enough donor capacity{where}: {len(rec_idx)} recipients "
                    f"but {len(don_idx)} donors used at most k={k} times each."
                )
            local = _constrained_matching(
                dist_matrix, k, don_weights[don_idx], tie_break
            )
        else:
            local, noad[rec_idx] = _nearest(
                dist_matrix, tie_break, don_weights[don_idx], rng
            )
        donor_indices[rec_idx] = don_idx[local]
        distances[rec_idx] = dist_matrix[np.arange(len(rec_idx)), local]

    mtc_ids = pd.DataFrame(
        {"rec.id": data_rec.index, "don.id": data_don.index[donor_indices]}
    )
    donor_indices = usable[donor_indices]

    results = {
        "mtc.ids": mtc_ids,
        "noad.index": donor_indices,
        "dist.rd": distances,
    }
    if not constrained:
        results["noad"] = noad

    return results


def _merge_legacy_weights(new, old, new_name, old_name):
    """Map a deprecated weight argument onto its current name."""
    if old is None:
        return new
    if new is not None:
        raise ValueError(f"Pass {new_name} or {old_name}, not both.")
    warnings.warn(
        f"{old_name} is deprecated; use {new_name}.",
        DeprecationWarning,
        stacklevel=3,
    )
    return old


def _weight_vector(weights, n, name) -> np.ndarray:
    """Weights as a float vector of length n (ones when not given)."""
    if weights is None:
        return np.ones(n)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (n,):
        raise ValueError(f"{name} has length {weights.size}, expected {n}")
    if not (np.isfinite(weights).all() and (weights >= 0).all()):
        raise ValueError(f"{name} must be finite and not negative")
    return weights


def _fill_missing(rec_data, don_data):
    """Replace missing matching values with pooled column means, with a warning."""
    if not (np.isnan(rec_data).any() or np.isnan(don_data).any()):
        return rec_data, don_data
    warnings.warn(
        "Missing values in the matching variables were replaced by pooled "
        "column means, which R's StatMatch doesn't do.",
        UserWarning,
        stacklevel=3,
    )
    both = np.vstack([rec_data, don_data])
    both[np.isinf(both).any(axis=1)] = np.nan  # these records can't be matched
    col_means = np.nanmean(both, axis=0)
    # Fill row-major copies, as 0.1.0 did: the memory order sets how NumPy
    # rounds the sums in _weighted_standardize, which can decide near-ties.
    rec_data, don_data = rec_data.copy(), don_data.copy()
    for data in (rec_data, don_data):
        rows, cols = np.nonzero(np.isnan(data))
        data[rows, cols] = col_means[cols]
    return rec_data, don_data


def _use_standardization(standardize, rec_weights, don_weights) -> bool:
    """Whether to standardize, given the ``standardize`` option."""
    if isinstance(standardize, str):  # "if_weighted", as in 0.1.0
        return not np.allclose(rec_weights, rec_weights[0]) or not np.allclose(
            don_weights, don_weights[0]
        )
    return bool(standardize)


def _standardize(rec_data, don_data, rec_weights, don_weights):
    """
    ``_weighted_standardize``, also where squares would overflow or vanish.

    A variable that large or small is first divided by a power of two, which
    changes no digit. Records of weight zero have no part in the mean, standard
    deviation or power, however far out they are. Every other result is the
    same to the last bit.
    """
    counted = []
    for data, weights in ((rec_data, rec_weights), (don_data, don_weights)):
        # Keep the memory order: it sets how NumPy rounds sums (_fill_missing).
        data = data.copy(order="K")
        data[weights == 0] = 0
        counted.append(data)
    exponents = _exponents(np.vstack(counted), axis=0)
    exponents[np.abs(exponents) < _EXTREME] = 0
    exponents = np.maximum(exponents, -1000)  # 2**1000 is a number, 2**1074 isn't

    counted = (np.ldexp(data, -exponents) for data in counted)
    mean, std = _weighted_mean_std(*counted, rec_weights, don_weights)
    # A variable without spread keeps its own units, however far out the records
    # of weight zero are.
    flat = std == 0
    mean, std = (
        np.where(flat, np.ldexp(mean, exponents), mean),
        np.where(flat, 1.0, std),
    )
    exponents = np.where(flat, 0, exponents)
    return tuple((np.ldexp(x, -exponents) - mean) / std for x in (rec_data, don_data))


def _distance_matrix(rec_data, don_data, dist_fun) -> np.ndarray:
    """Distances between every recipient (rows) and donor (columns)."""
    name = dist_fun.lower()
    if name not in _METRICS:
        raise ValueError(f"dist_fun must be one of {tuple(_METRICS)}, got {dist_fun!r}")
    metric = {
        "euclidean": _euclidean,
        "mahalanobis": _mahalanobis,
        "cosine": _cosine,
    }.get(name, partial(cdist, metric=_METRICS[name]))
    return _between_complete_records(rec_data, don_data, metric)


def _between_complete_records(rec_data, don_data, metric) -> np.ndarray:
    """
    Apply ``metric`` to the records without missing or infinite values.

    Distances to and from the other records are NaN. Metrics disagree about a
    missing value (SciPy's Chebyshev distance ignores it), and one would spoil a
    range or covariance taken over all records, so ``metric`` never sees any.
    """
    rec_ok = np.isfinite(rec_data).all(axis=1)
    don_ok = np.isfinite(don_data).all(axis=1)
    if not (rec_ok.all() and don_ok.all()):
        dist = np.full((len(rec_data), len(don_data)), np.nan)
        if rec_ok.any() and don_ok.any():
            dist[np.ix_(rec_ok, don_ok)] = _between_complete_records(
                rec_data[rec_ok], don_data[don_ok], metric
            )
        return dist
    with np.errstate(all="ignore"):
        dist = metric(rec_data, don_data)
    if not np.isfinite(dist).all():
        raise ValueError(
            "Some distances are undefined or too large to represent. Rescale the "
            "matching variables, or use another dist_fun."
        )
    return dist


def _exponents(data, **axis) -> np.ndarray:
    """
    Powers of two that bring each row or column of the data to at most 1 in size.

    Dividing by them changes no digit of the data. Distances computed from the
    result are the same, but their squares can't overflow or vanish.
    """
    return np.frexp(np.abs(data).max(initial=0, **axis))[1]


def _scale_columns(rec_data, don_data) -> tuple[np.ndarray, np.ndarray]:
    """Divide each column by a power of two, the same one in both data sets."""
    exponents = _exponents(np.vstack([rec_data, don_data]), axis=0)
    return np.ldexp(rec_data, -exponents), np.ldexp(don_data, -exponents)


def _euclidean(rec_data, don_data) -> np.ndarray:
    """
    Euclidean distances, also where squared differences overflow or vanish.

    Each such pair of records is measured again after dividing its differences
    by a power of two, which changes no digit of the distance.
    """
    dist = cdist(rec_data, don_data)
    extreme = (dist < 2.0**-_EXTREME) | (dist > 2.0**_EXTREME)
    origin = np.zeros((1, rec_data.shape[1]))
    for i in np.flatnonzero(extreme.any(axis=1)):
        diff = rec_data[i] - don_data[extreme[i]]
        exponents = _exponents(diff, axis=1, keepdims=True)
        lengths = cdist(np.ldexp(diff, -exponents), origin)
        dist[i, extreme[i]] = np.ldexp(lengths, exponents)[:, 0]
    return dist


def _cosine(rec_data, don_data) -> np.ndarray:
    """Cosine distances. As in R, an all-zero record is at 1 from any other."""
    rec_data, don_data = (
        np.ldexp(x, -_exponents(x, axis=1, keepdims=True)) for x in (rec_data, don_data)
    )
    dist = cdist(rec_data, don_data, metric="cosine")
    zero_rec = ~rec_data.any(axis=1)
    zero_don = ~don_data.any(axis=1)
    dist[zero_rec[:, None] != zero_don] = 1
    dist[zero_rec[:, None] & zero_don] = 0
    return dist


def _mahalanobis(rec_data, don_data) -> np.ndarray:
    """
    Mahalanobis distances, for the covariance of both data sets together.

    R inverts the covariance matrix. This takes the singular value decomposition
    of the data instead, which keeps twice as many digits when variables are
    nearly collinear, and scales every variable first, so units don't matter.
    A constant variable adds nothing to any distance, and is left out.

    Donors as near as the nearest one, but for rounding, are put at exactly its
    distance, so that they count as tied. That can join a few donors whose
    distances differ by as little as rounding does.
    """
    data = np.vstack(_scale_columns(rec_data, don_data))
    data = data[:, np.ptp(data, axis=0) > 0]
    rec_data, don_data = data[: len(rec_data)], data[len(rec_data) :]
    dist = np.zeros((len(rec_data), len(don_data)))
    if not data.size:
        return dist

    z = data - data[0]  # keeps the digits of a variable that hardly varies
    z = z - z.mean(axis=0)
    sd = z.std(axis=0, ddof=1)
    _, s, vt = np.linalg.svd(z / sd, full_matrices=False)
    if len(s) < data.shape[1] or s[-1] <= _COLLINEAR * s[0]:
        raise ValueError(
            "Mahalanobis distance is undefined: the matching variables are "
            "collinear, or a donation class has too few records to tell."
        )
    # Differences times these weights, one column per axis, have unit covariance.
    axes = vt.T / s * np.sqrt(len(data) - 1) / sd[:, None]
    # Weight the differences, not the records: equal and opposite differences
    # then give exactly equal distances, so ties survive, and none is negative.
    for axis in axes.T:
        along = np.zeros_like(dist)
        for x_rec, x_don, weight in zip(rec_data.T, don_data.T, axis):
            along += np.subtract.outer(x_rec, x_don) * weight
        dist = np.hypot(dist, along)  # squares could overflow or vanish
    # Rounding errors grow with the condition number, s[0] / s[-1].
    tolerance = 8 * len(s) * np.finfo(float).eps * s[0] / s[-1]
    nearest = dist.min(axis=1, keepdims=True)
    return np.where(dist <= nearest * (1 + tolerance), nearest, dist)


def _smallest_distances(dist_matrix) -> np.ndarray:
    """Each recipient's smallest distance, over donors where it is defined."""
    smallest = np.fmin.reduce(dist_matrix, axis=1)  # NaN only if all are NaN
    undefined = np.flatnonzero(np.isnan(smallest))
    if undefined.size:
        raise ValueError(
            f"{undefined.size} recipients have no donor at a defined distance "
            f"(first position in the block: {undefined[0]})."
        )
    return smallest


def _nearest(dist_matrix, tie_break, don_weights, rng):
    """Nearest donor per recipient, breaking ties as ``tie_break`` says."""
    is_min = dist_matrix == dist_matrix.min(axis=1, keepdims=True)
    donor_indices = is_min.argmax(axis=1)  # the first donor at the minimum
    noad = is_min.sum(axis=1)

    if tie_break == "random":
        for i in np.flatnonzero(noad > 1):
            tied = np.flatnonzero(is_min[i])
            w = don_weights[tied]
            p = w / w.sum() if w.sum() > 0 else None
            donor_indices[i] = rng.choice(tied, p=p)

    return donor_indices, noad


def _weighted_standardize(
    rec_data: np.ndarray,
    don_data: np.ndarray,
    rec_weights: np.ndarray,
    don_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Standardize data using weighted means and standard deviations.

    Parameters
    ----------
    rec_data : np.ndarray
        Recipient data matrix.
    don_data : np.ndarray
        Donor data matrix.
    rec_weights : np.ndarray
        Weights for recipients.
    don_weights : np.ndarray
        Weights for donors.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Standardized recipient and donor data.
    """
    mean, std = _weighted_mean_std(rec_data, don_data, rec_weights, don_weights)

    # Avoid division by zero
    std = np.where(std == 0, 1.0, std)

    return (rec_data - mean) / std, (don_data - mean) / std


def _weighted_mean_std(rec_data, don_data, rec_weights, don_weights):
    """Pooled weighted mean and standard deviation of each variable."""
    total_weight = np.sum(rec_weights) + np.sum(don_weights)

    weighted_sum_rec = np.sum(rec_data * rec_weights[:, np.newaxis], axis=0)
    weighted_sum_don = np.sum(don_data * don_weights[:, np.newaxis], axis=0)
    weighted_mean = (weighted_sum_rec + weighted_sum_don) / total_weight

    # Compute weighted variance
    dev_rec = rec_data - weighted_mean
    dev_don = don_data - weighted_mean
    weighted_sq_dev_rec = np.sum(dev_rec**2 * rec_weights[:, np.newaxis], axis=0)
    weighted_sq_dev_don = np.sum(dev_don**2 * don_weights[:, np.newaxis], axis=0)
    weighted_var = (weighted_sq_dev_rec + weighted_sq_dev_don) / total_weight
    return weighted_mean, np.sqrt(weighted_var)


def _constrained_matching(
    dist_matrix: np.ndarray, k: int, don_weights: np.ndarray, tie_break: str
) -> np.ndarray:
    """
    Donor of each recipient in the cheapest assignment using donors <= k times.

    Several assignments can share the least total distance. Which of them the
    solver returns is arbitrary but repeatable, and doesn't depend on weights.
    """
    cost = dist_matrix
    if tie_break == "first" and don_weights.max() > 0:
        # As 0.1.0 did: a small charge for each use of a lower-weight donor.
        cost = cost + (1 - don_weights / don_weights.max()) * 1e-10
    n_rec, n_don = cost.shape
    rows, cols = linear_sum_assignment(np.tile(cost, (1, k)))
    donors = np.empty(n_rec, dtype=int)
    donors[rows] = cols % n_don
    return donors
