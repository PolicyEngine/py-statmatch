"""Implementation of RANDwNND.hotdeck (Random Distance Hot Deck) matching."""

from typing import Dict, List, Optional, Union
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from statmatch._ids import class_blocks, match_ids
from statmatch._random import RandomState, resolve_rng
from statmatch.nnd_hotdeck import (
    _METRICS,
    _between_complete_records,
    _distance_matrix,
    _smallest_distances,
    _to_unit_scale,
    _weight_vector,
)


def rand_hotdeck(
    data_rec: pd.DataFrame,
    data_don: pd.DataFrame,
    match_vars: Optional[List[str]] = None,
    don_class: Optional[str] = None,
    dist_fun: str = "manhattan",
    cut_don: str = "rot",
    k: Optional[Union[int, float]] = None,
    weight_don: Optional[str] = None,
    keep_t: bool = False,
    random_state: RandomState = None,
) -> Dict[str, Union[np.ndarray, pd.DataFrame]]:
    """
    Implement the Random Distance Hot Deck (RANDwNND.hotdeck) method.

    For each recipient record, a subset of the closest donors is retained
    and then a donor is selected at random from this subset.

    Parameters
    ----------
    data_rec : pd.DataFrame
        The recipient data set.
    data_don : pd.DataFrame
        The donor data set.
    match_vars : Optional[List[str]], default=None
        List of variable names to use for matching. If None, random
        selection without distance calculation.
    don_class : Optional[str], default=None
        Variable name defining donation classes. If specified, matches are
        constrained within the same class.
    dist_fun : str, default="manhattan"
        Distance function to use. Options: "euclidean", "manhattan",
        "mahalanobis", "minimax" (or "chebyshev"), "cosine", "gower". A donor
        with a missing or infinite matching value is left out, whatever the
        distance; a recipient with no other donor is an error.
    cut_don : str, default="rot"
        Method for selecting donor subset:
        - "rot": Use ceil(sqrt(n_donors)) closest donors
        - "span": Use ceil(n_donors * k) closest donors (k is proportion)
        - "exact": Use exactly k closest donors
        - "min": Use only minimum distance donor(s)
        - "k.dist": Use donors within distance k
    k : Optional[Union[int, float]], default=None
        Parameter for cut_don. Required for "span" (above 0), "exact" (a whole
        number, at least 1) and "k.dist" (at least 0).
    weight_don : Optional[str], default=None
        Variable name for donor weights. If provided, donors are selected
        with probability proportional to their weights.
    keep_t : bool, default=False
        If True, print information about donation class processing.
    random_state : None, int, np.random.Generator or np.random.RandomState
        Source of randomness for the draws. ``None`` uses NumPy's global
        generator, so ``np.random.seed`` applies.

    Returns
    -------
    Dict[str, Union[np.ndarray, pd.DataFrame]]
        Dictionary containing:
        - 'mtc.ids': DataFrame with recipient and donor index labels
          (``don.id`` is missing where no donor was available)
        - 'noad.index': Array of donor positions (0-based; -1 if none)
        - 'sum.dist': DataFrame with distance summary statistics
        - 'noad': Array with number of available donors for each recipient
    """
    # Validate cut_don parameter
    valid_cut_don = ["rot", "span", "exact", "min", "k.dist"]
    if cut_don not in valid_cut_don:
        raise ValueError(f"Invalid cut_don '{cut_don}'. Must be one of {valid_cut_don}")

    # Validate dist_fun parameter
    valid_dist_fun = [*_METRICS, "gower"]
    if dist_fun.lower() not in valid_dist_fun:
        raise ValueError(
            f"Invalid dist_fun '{dist_fun}'. Must be one of {valid_dist_fun}"
        )

    # Validate k parameter for methods that require it
    if cut_don in ["span", "exact", "k.dist"]:
        if k is None:
            raise ValueError(f"k is required when cut_don='{cut_don}'")
        in_range = {
            "span": 0 < k < np.inf,
            "exact": k >= 1 and float(k).is_integer(),
            "k.dist": k >= 0,
        }
        if not in_range[cut_don]:
            raise ValueError(f"k={k} is out of range for cut_don='{cut_don}'")

    # Validate match_vars
    if match_vars is not None:
        for var in match_vars:
            if var not in data_rec.columns:
                raise ValueError(f"Match variable '{var}' not found in recipient data")
            if var not in data_don.columns:
                raise ValueError(f"Match variable '{var}' not found in donor data")

    # Validate don_class
    if don_class is not None:
        if don_class not in data_rec.columns:
            raise ValueError(
                f"Donation class '{don_class}' not found in recipient data"
            )
        if don_class not in data_don.columns:
            raise ValueError(f"Donation class '{don_class}' not found in donor data")

    # Validate weight_don
    if weight_don is not None and weight_don not in data_don.columns:
        raise ValueError(f"Weight variable '{weight_don}' not found in donor data")

    n_rec = len(data_rec)
    rng = resolve_rng(random_state)
    weights = np.ones(len(data_don))
    if weight_don is not None:
        weights = _weight_vector(data_don[weight_don], len(data_don), weight_don)

    donor_indices = np.full(n_rec, -1)
    noad = np.zeros(n_rec, dtype=int)
    summary = np.full((n_rec, 5), np.nan)  # min, max, sd, cut, dist.rd

    for label, rec_idx, don_idx in class_blocks(
        data_rec, data_don, don_class, in_order=True
    ):
        if keep_t and don_class is not None:
            print(f"Selecting donors for donation class: {label}")
        w = weights[don_idx]

        if match_vars is None:
            # Random selection, without distances
            probs = None if weight_don is None else w / w.sum()
            local = rng.choice(len(don_idx), size=len(rec_idx), replace=True, p=probs)
            donor_indices[rec_idx] = don_idx[local]
            noad[rec_idx] = len(don_idx)
            continue

        dist_matrix = _compute_distances(
            data_rec[match_vars].iloc[rec_idx].to_numpy(dtype=float),
            data_don[match_vars].iloc[don_idx].to_numpy(dtype=float),
            dist_fun,
        )
        _smallest_distances(dist_matrix)  # raises if a recipient has no distance
        effective_k = _get_effective_k(cut_don, k, len(don_idx))

        for i, distances in zip(rec_idx, dist_matrix):
            # The subset of closest donors, and a (weighted) draw from it
            near, cut = _get_donor_subset(distances, cut_don, k, effective_k)
            noad[i] = len(near)
            taken = np.nan
            if len(near) > 0:
                draw = near[0]
                if len(near) > 1:
                    draw = near[rng.choice(len(near), p=w[near] / w[near].sum())]
                donor_indices[i] = don_idx[draw]
                taken = distances[draw]
            summary[i] = (
                np.nanmin(distances),
                np.nanmax(distances),
                np.nanstd(distances),
                cut,
                taken,
            )

    return {
        "mtc.ids": match_ids(data_rec, data_don, donor_indices),
        "noad.index": donor_indices,
        "sum.dist": None
        if match_vars is None
        else pd.DataFrame(summary, columns=["min", "max", "sd", "cut", "dist.rd"]),
        "noad": noad,
    }


def _compute_distances(
    rec_data: np.ndarray,
    don_data: np.ndarray,
    dist_fun: str,
) -> np.ndarray:
    """Compute distance matrix between recipients and donors."""
    if dist_fun.lower() == "gower":
        return _between_complete_records(rec_data, don_data, _gower)
    return _distance_matrix(rec_data, don_data, dist_fun)


def _gower(rec_data: np.ndarray, don_data: np.ndarray) -> np.ndarray:
    """Simplified Gower distance for numeric data."""
    # Normalize each variable to a range of 1
    data = _to_unit_scale(np.vstack([rec_data, don_data]), axis=0)
    ranges = np.ptp(data, axis=0)
    ranges[ranges == 0] = 1  # Avoid division by zero
    data = data / ranges
    dist = cdist(data[: len(rec_data)], data[len(rec_data) :], metric="cityblock")
    return dist / data.shape[1]


def _get_effective_k(
    cut_don: str,
    k: Optional[Union[int, float]],
    n_don: int,
) -> int:
    """Calculate effective k based on cut_don method."""
    if cut_don == "rot":
        return int(np.ceil(np.sqrt(n_don)))
    elif cut_don == "span":
        return int(np.ceil(n_don * k))
    elif cut_don == "exact":
        return int(k)
    elif cut_don == "min":
        return 1  # Will be handled specially
    elif cut_don == "k.dist":
        return n_don  # Will be handled specially
    return n_don


def _get_donor_subset(
    distances: np.ndarray,
    cut_don: str,
    k: Optional[Union[int, float]],
    effective_k: int,
) -> tuple:
    """Positions of the closest donors that cut_don allows, and its cut-off."""
    if cut_don == "min":
        # Only donors with minimum distance
        cut_d = np.nanmin(distances)
        return np.flatnonzero(distances == cut_d), cut_d
    if cut_don == "k.dist":
        # Donors within distance k
        return np.flatnonzero(distances <= k), k
    # The closest donors, leaving out undefined distances (sorted last)
    n_defined = np.count_nonzero(~np.isnan(distances))
    subset = np.argsort(distances)[: min(effective_k, n_defined)]
    return subset, distances[subset[-1]]
