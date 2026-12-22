"""Shared handling of index labels and donation classes."""

import numpy as np
import pandas as pd


def match_ids(
    data_rec: pd.DataFrame, data_don: pd.DataFrame, donor_positions: np.ndarray
) -> pd.DataFrame:
    """Recipient and donor index labels for each match, in recipient order.

    ``donor_positions`` holds 0-based donor row positions, with -1 for a
    recipient that got no donor (its ``don.id`` is then missing). Labels, not
    positions, are what ``create_fused`` looks up, as in R's StatMatch.
    """
    donor_positions = np.asarray(donor_positions, dtype=int)
    found = donor_positions >= 0
    if found.all():
        don_ids = data_don.index.take(donor_positions)
    else:
        don_ids = np.full(donor_positions.size, None, dtype=object)
        don_ids[found] = data_don.index.take(donor_positions[found])
    return pd.DataFrame({"rec.id": data_rec.index, "don.id": don_ids})


def is_missing(label) -> bool:
    """Whether a label is missing (None, NaN, NaT or pd.NA)."""
    return bool(pd.api.types.is_scalar(label) and pd.isna(label))


def rows_by_class(classes: pd.Series) -> dict:
    """Row positions of each class, in order of first appearance.

    Compares labels as Python objects, which is exact. NumPy would turn a
    nullable integer column with a missing value into floats, and so merge
    different integers above 2**53. Rows with a missing class are left out.
    """
    rows = {}
    for i, label in enumerate(classes.astype(object).tolist()):
        if not is_missing(label):
            rows.setdefault(label, []).append(i)
    return {label: np.array(positions) for label, positions in rows.items()}


def class_blocks(data_rec, data_don, don_class, in_order=False) -> list:
    """(class, recipient positions, donor positions) for each donation class.

    Classes come in order of first appearance among the recipients, or sorted
    with ``in_order``. Without ``don_class``, one block holds everything.
    """
    if don_class is None:
        return [(None, np.arange(len(data_rec)), np.arange(len(data_don)))]
    rec_rows = rows_by_class(data_rec[don_class])
    don_rows = rows_by_class(data_don[don_class])
    n_missing = len(data_rec) - sum(map(len, rec_rows.values()))
    if n_missing:
        raise ValueError(f"{n_missing} recipients have a missing '{don_class}'")
    for label in rec_rows:
        if label not in don_rows:
            raise ValueError(f"No donors found for class '{label}'")
    labels = sorted(rec_rows) if in_order else rec_rows
    return [(label, rec_rows[label], don_rows[label]) for label in labels]
