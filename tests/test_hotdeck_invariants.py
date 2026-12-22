"""Properties the hot decks must hold for every input.

- Unconstrained ``nnd_hotdeck`` takes a donor at the smallest distance, and
  ``noad`` counts the donors at that distance.
- ``tie_break="random"`` only ever picks among those donors, reproducibly for
  a fixed ``random_state``.
- Without standardization, unconstrained matching ignores the weights except
  to draw among tied donors.
- With standardization, rescaling a matching variable changes no match.
- Constrained matching never uses a donor more than ``k`` times, within
  donation classes too, and donation classes are never crossed.
- Constrained matching reaches the least total distance, to rounding, and
  weights don't change it.
- A record with a missing or infinite value is never a donor, and changes
  nothing for the others, whatever the distance.
- Distances are right however much the sizes of the values differ.
- Donation classes are compared exactly, whatever their type.
- Mahalanobis distances are right to at least six digits, or raise. They
  don't depend on the variables' units.
- Rescaling all the data changes no donor, whatever the distance.
- ``mtc.ids`` holds index labels, so ``create_fused`` gives the same answer
  whatever the index.
- ``create_fused`` donates every value unchanged, and unmatched recipients
  change nothing for the others.
"""

from decimal import Decimal
import itertools
import math
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy.spatial.distance import cdist

from statmatch import create_fused, mi_matching, nnd_hotdeck, rand_hotdeck
from statmatch.bayesian_matching import bayesian_match
from statmatch.nnd_hotdeck import _METRICS
from statmatch.ot_matching import ot_hotdeck
from statmatch.rank_hotdeck import rank_nnd_hotdeck
from statmatch.survey_utils import weighted_distance

SETTINGS = settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


@st.composite
def frames(draw, max_rec=12, max_don=10, n_classes=1):
    """Small recipient and donor frames on a coarse grid, so ties are common."""
    n_rec = draw(st.integers(1, max_rec))
    # Enough donors to give every class one.
    n_don = draw(st.integers(n_classes, max_don))
    values = st.integers(-3, 3)
    rec = pd.DataFrame(
        {
            "x": draw(st.lists(values, min_size=n_rec, max_size=n_rec)),
            "y": draw(st.lists(values, min_size=n_rec, max_size=n_rec)),
        },
        dtype=float,
    )
    don = pd.DataFrame(
        {
            "x": draw(st.lists(values, min_size=n_don, max_size=n_don)),
            "y": draw(st.lists(values, min_size=n_don, max_size=n_don)),
        },
        dtype=float,
    )
    weights = np.array(
        draw(
            st.lists(
                st.floats(0.1, 10, allow_nan=False),
                min_size=n_don,
                max_size=n_don,
            )
        )
    )
    if n_classes > 1:
        classes = st.integers(0, n_classes - 1)
        rec["g"] = draw(st.lists(classes, min_size=n_rec, max_size=n_rec))
        don_g = draw(st.lists(classes, min_size=n_don, max_size=n_don))
        # Every recipient class needs a donor: the first donors cover them.
        needed = sorted(set(rec["g"]))
        don_g[: len(needed)] = needed
        don["g"] = don_g
    return rec, don, weights


@SETTINGS
@given(frames(), st.sampled_from(["random", "first"]), st.integers(0, 2**31 - 1))
def test_nearest_takes_a_donor_at_the_smallest_distance(data, tie_break, seed):
    rec, don, w = data
    out = nnd_hotdeck(
        rec,
        don,
        ["x", "y"],
        don_weights=w,
        tie_break=tie_break,
        random_state=seed,
    )
    dist = cdist(rec[["x", "y"]], don[["x", "y"]])
    smallest = dist.min(axis=1)
    taken = dist[np.arange(len(rec)), out["noad.index"]]
    np.testing.assert_array_equal(taken, smallest)
    np.testing.assert_array_equal(out["dist.rd"], smallest)
    np.testing.assert_array_equal(out["noad"], (dist == smallest[:, None]).sum(1))
    if tie_break == "first":
        np.testing.assert_array_equal(out["noad.index"], dist.argmin(axis=1))


@SETTINGS
@given(frames(), st.integers(0, 2**31 - 1))
def test_random_ties_are_reproducible(data, seed):
    rec, don, w = data
    a = nnd_hotdeck(rec, don, ["x", "y"], don_weights=w, random_state=seed)
    b = nnd_hotdeck(rec, don, ["x", "y"], don_weights=w, random_state=seed)
    np.testing.assert_array_equal(a["noad.index"], b["noad.index"])


@SETTINGS
@given(frames(), st.sampled_from(["random", "first"]))
def test_without_standardization_weights_only_draw_among_ties(data, tie_break):
    rec, don, w = data
    unweighted = nnd_hotdeck(rec, don, ["x", "y"], tie_break=tie_break, random_state=1)
    weighted = nnd_hotdeck(
        rec, don, ["x", "y"], don_weights=w, tie_break=tie_break, random_state=1
    )
    np.testing.assert_array_equal(unweighted["dist.rd"], weighted["dist.rd"])
    if tie_break == "first":
        np.testing.assert_array_equal(unweighted["noad.index"], weighted["noad.index"])


@pytest.mark.parametrize("seed", range(5))
def test_standardized_matching_ignores_units(seed):
    rng = np.random.default_rng(seed)
    rec = pd.DataFrame({"x": rng.normal(size=40), "y": rng.normal(size=40)})
    don = pd.DataFrame({"x": rng.normal(size=30), "y": rng.normal(size=30)})
    w = rng.uniform(0.5, 2, 30)
    base = nnd_hotdeck(rec, don, ["x", "y"], don_weights=w, standardize=True)
    scaled_rec, scaled_don = rec.copy(), don.copy()
    for frame in (scaled_rec, scaled_don):
        frame["x"] = frame["x"] * 50_000 + 7
    scaled = nnd_hotdeck(
        scaled_rec, scaled_don, ["x", "y"], don_weights=w, standardize=True
    )
    np.testing.assert_array_equal(base["noad.index"], scaled["noad.index"])


def test_equal_weights_no_longer_switch_the_scale():
    """0.1.0 standardized only when some weight differed; 0.2.0 does not."""
    rng = np.random.default_rng(0)
    don = pd.DataFrame({"a": rng.normal(5e4, 2e4, 200), "b": rng.integers(0, 11, 200)})
    rec = pd.DataFrame({"a": rng.normal(5e4, 2e4, 50), "b": rng.integers(0, 11, 50)})
    nudged = np.ones(200)
    nudged[0] = 1.001
    kw = dict(tie_break="first")
    equal = nnd_hotdeck(rec, don, ["a", "b"], don_weights=np.ones(200), **kw)
    unequal = nnd_hotdeck(rec, don, ["a", "b"], don_weights=nudged, **kw)
    np.testing.assert_array_equal(equal["noad.index"], unequal["noad.index"])
    legacy = dict(tie_break="first", standardize="if_weighted")
    old_equal = nnd_hotdeck(rec, don, ["a", "b"], don_weights=np.ones(200), **legacy)
    old_unequal = nnd_hotdeck(rec, don, ["a", "b"], don_weights=nudged, **legacy)
    assert (old_equal["noad.index"] != old_unequal["noad.index"]).mean() > 0.5


def test_random_ties_spread_over_tied_donors_like_r():
    """R's NND.hotdeck used 192 distinct donors here; 0.1.0 used 3."""
    don = pd.DataFrame({"x": np.repeat([0.0, 1.0, 2.0], 100)})
    rec = pd.DataFrame({"x": np.random.default_rng(0).integers(0, 3, 300)}, dtype=float)
    first = nnd_hotdeck(rec, don, ["x"], tie_break="first")
    spread = nnd_hotdeck(rec, don, ["x"], random_state=0)
    assert len(np.unique(first["noad.index"])) == 3
    assert len(np.unique(spread["noad.index"])) > 150
    assert (spread["noad"] == 100).all()


def test_random_ties_follow_donor_weights():
    don = pd.DataFrame({"x": [0.0, 0.0, 5.0]})
    rec = pd.DataFrame({"x": np.zeros(4000)})
    out = nnd_hotdeck(rec, don, ["x"], don_weights=[1.0, 3.0, 100.0], random_state=0)
    share = np.mean(out["noad.index"] == 1)
    assert 0.72 < share < 0.78  # 3 / (1 + 3); donor 2 is never closest
    assert not (out["noad.index"] == 2).any()


@SETTINGS
@given(frames(n_classes=3), st.integers(1, 3))
def test_constrained_cap_holds_within_donation_classes(data, k):
    rec, don, w = data
    counts_rec = rec["g"].value_counts()
    counts_don = don["g"].value_counts()
    feasible = all(counts_rec[g] <= k * counts_don.get(g, 0) for g in counts_rec.index)
    kwargs = dict(
        don_class="g", k=k, constr_alg="hungarian", don_weights=w, standardize=True
    )
    if not feasible:
        with pytest.raises(ValueError, match="Not enough donor capacity"):
            nnd_hotdeck(rec, don, ["x", "y"], **kwargs)
        return
    out = nnd_hotdeck(rec, don, ["x", "y"], **kwargs)
    assert np.bincount(out["noad.index"], minlength=len(don)).max() <= k
    assert (don["g"].to_numpy()[out["noad.index"]] == rec["g"].to_numpy()).all()


@SETTINGS
@given(frames(n_classes=3), st.sampled_from(["random", "first"]))
def test_nearest_never_crosses_donation_classes(data, tie_break):
    rec, don, w = data
    out = nnd_hotdeck(
        rec, don, ["x", "y"], don_class="g", tie_break=tie_break, random_state=0
    )
    assert (don["g"].to_numpy()[out["noad.index"]] == rec["g"].to_numpy()).all()


def test_constrained_without_classes_matches_whole_assignment():
    """With one class, don_class gives the same assignment as no classes."""
    rng = np.random.default_rng(3)
    rec = pd.DataFrame({"x": rng.normal(size=12), "g": 1})
    don = pd.DataFrame({"x": rng.normal(size=6), "g": 1})
    kw = dict(k=2, constr_alg="hungarian")
    whole = nnd_hotdeck(rec, don, ["x"], **kw)
    classed = nnd_hotdeck(rec, don, ["x"], don_class="g", **kw)
    np.testing.assert_array_equal(whole["noad.index"], classed["noad.index"])


def test_capacity_shortfall_says_so():
    with pytest.raises(ValueError, match="Not enough donor capacity"):
        nnd_hotdeck(
            pd.DataFrame({"x": [0.0, 1.0, 2.0]}),
            pd.DataFrame({"x": [0.0]}),
            ["x"],
            k=2,
            constr_alg="hungarian",
        )


def _shuffled(frame, seed):
    """The frame with its rows shuffled and its RangeIndex kept."""
    return frame.sample(frac=1, random_state=seed)


@pytest.mark.parametrize("seed", range(3))
def test_rand_hotdeck_ids_are_labels(seed):
    don = pd.DataFrame({"x": [0.0, 10.0, 20.0, 30.0], "z": ["d0", "d1", "d2", "d3"]})
    rec = pd.DataFrame({"x": [30.0, 0.0, 20.0, 10.0, 0.0]})
    rec_s, don_s = _shuffled(rec, seed), _shuffled(don, seed + 10)
    m = rand_hotdeck(rec_s, don_s, ["x"], cut_don="min", random_state=0)
    fused = create_fused(rec_s, don_s, m["mtc.ids"], z_vars=["z"])
    expected = {0.0: "d0", 10.0: "d1", 20.0: "d2", 30.0: "d3"}
    assert [expected[x] for x in fused["x"]] == fused["z"].tolist()
    assert list(m["mtc.ids"]["rec.id"]) == list(rec_s.index)


def test_rank_hotdeck_ids_are_labels():
    don = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=["a", "b", "c"])
    rec = pd.DataFrame({"x": [3.0, 1.0]}, index=["r1", "r2"])
    m = rank_nnd_hotdeck(rec, don, var_rec="x", var_don="x")
    assert set(m["mtc.ids"]["don.id"]) <= {"a", "b", "c"}
    assert list(m["mtc.ids"]["rec.id"]) == ["r1", "r2"]
    np.testing.assert_array_equal(
        don.index.take(m["noad.index"]), m["mtc.ids"]["don.id"]
    )


def test_create_fused_rejects_ids_that_are_not_labels():
    don = pd.DataFrame({"x": [0.0, 1.0], "z": [5, 6]}, index=[10, 11])
    rec = pd.DataFrame({"x": [0.0]}, index=[7])
    positional = pd.DataFrame({"rec.id": [0], "don.id": [0]})
    with pytest.raises(ValueError, match="not in mtc_ids"):
        create_fused(rec, don, positional, z_vars=["z"])
    wrong_donor = pd.DataFrame({"rec.id": [7], "don.id": [0]})
    with pytest.raises(ValueError, match="not in data_don's index"):
        create_fused(rec, don, wrong_donor, z_vars=["z"])


def test_create_fused_leaves_unmatched_recipients_missing():
    don = pd.DataFrame({"x": [0.0, 100.0], "z": [1.0, 2.0]})
    rec = pd.DataFrame({"x": [0.0, 50.0]})
    m = rand_hotdeck(rec, don, ["x"], cut_don="k.dist", k=1.0, random_state=0)
    assert m["noad.index"][1] == -1
    fused = create_fused(rec, don, m["mtc.ids"], z_vars=["z"])
    assert fused["z"].iloc[0] == 1.0 and np.isnan(fused["z"].iloc[1])


def test_mixed_mtc_leaves_the_global_generator_alone():
    from statmatch.mixed_mtc import mixed_mtc

    rng = np.random.default_rng(42)
    don = pd.DataFrame({"x": rng.normal(size=60), "z": rng.normal(size=60)})
    rec = pd.DataFrame({"x": rng.normal(size=40), "y": rng.normal(size=40)})
    kw = dict(match_vars=["x"], y_rec="y", z_don="z", micro=True)

    np.random.seed(0)
    expected = np.random.random()
    np.random.seed(0)
    a = mixed_mtc(rec, don, random_state=1, **kw)
    assert np.random.random() == expected
    b = mixed_mtc(rec, don, random_state=1, **kw)
    pd.testing.assert_frame_equal(a["mtc.ids"], b["mtc.ids"])


def test_deprecated_and_unimplemented_arguments():
    rec = pd.DataFrame({"x": [0.0, 1.0]})
    don = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    with pytest.raises(ValueError, match="not both"):
        nnd_hotdeck(rec, don, ["x"], w_don=[1, 1, 1], don_weights=[1, 1, 1])
    with pytest.raises(NotImplementedError, match="cut_don"):
        nnd_hotdeck(rec, don, ["x"], cut_don="rot")
    with pytest.warns(UserWarning, match="k is ignored"):
        nnd_hotdeck(rec, don, ["x"], k=2)
    with pytest.raises(ValueError, match="tie_break"):
        nnd_hotdeck(rec, don, ["x"], tie_break="last")
    with pytest.raises(ValueError, match="standardize"):
        nnd_hotdeck(rec, don, ["x"], standardize="yes")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nnd_hotdeck(rec, don, ["x"], k=1, constr_alg="hungarian")


@pytest.mark.parametrize(
    "old, new, weights",
    [("w_don", "don_weights", [1, 50, 1]), ("w_rec", "rec_weights", [1, 50])],
)
def test_deprecated_weight_names_still_weight(old, new, weights):
    rec = pd.DataFrame({"x": [0.0, 9.0]})
    don = pd.DataFrame({"x": [1.0, 5.0, 30.0]})
    with pytest.warns(DeprecationWarning, match=old):
        a = nnd_hotdeck(rec, don, ["x"], standardize=True, **{old: weights})
    b = nnd_hotdeck(rec, don, ["x"], standardize=True, **{new: weights})
    unweighted = nnd_hotdeck(rec, don, ["x"], standardize=True)
    np.testing.assert_array_equal(a["dist.rd"], b["dist.rd"])
    assert not np.allclose(a["dist.rd"], unweighted["dist.rd"])


def test_constr_alg_alone_caps_donors_at_one_use():
    rec = pd.DataFrame({"x": [0.0, 0.1]})
    don = pd.DataFrame({"x": [0.0, 5.0]})
    out = nnd_hotdeck(rec, don, ["x"], constr_alg="hungarian")
    assert sorted(out["noad.index"].tolist()) == [0, 1]


def _assignments(n_rec, n_don, k):
    """Every way to give each recipient a donor, using donors at most k times."""
    for donors in itertools.product(range(n_don), repeat=n_rec):
        if max(donors.count(j) for j in donors) <= k:
            yield list(donors)


# Coordinates whose distances are tiny, huge, tied, or tied only to rounding.
COORDS = st.sampled_from(
    [0.0, 1.0, -1.0, 2.0, 1e-13, 1e-9, 0.1, 0.2, 0.3, 1 / 3, 1e8, 2e15, 1e16, 1e-150]
)


@SETTINGS
@given(
    st.lists(COORDS, min_size=1, max_size=4),
    st.lists(COORDS, min_size=2, max_size=4),
    st.data(),
)
def test_constrained_total_is_least_whatever_the_weights(x_rec, x_don, data):
    """By brute force, in exact arithmetic."""
    k = data.draw(st.integers(math.ceil(len(x_rec) / len(x_don)), 3))
    w = data.draw(st.lists(st.integers(0, 4), min_size=len(x_don), max_size=len(x_don)))
    rec, don = pd.DataFrame({"x": x_rec}), pd.DataFrame({"x": x_don})
    kw = dict(k=k, constr_alg="hungarian", dist_fun="manhattan")
    out = nnd_hotdeck(rec, don, ["x"], **kw)
    dist = np.abs(np.subtract.outer(x_rec, x_don))
    exact = [[Fraction(d) for d in row] for row in dist.tolist()]

    def total(donors):
        return sum(row[j] for row, j in zip(exact, donors))

    least = min(map(total, _assignments(*dist.shape, k)))
    assert total(out["noad.index"].tolist()) <= least * (1 + Fraction(1e-14))
    with pytest.warns(UserWarning, match="don_weights has no effect"):
        weighted = nnd_hotdeck(rec, don, ["x"], don_weights=w, **kw)
    np.testing.assert_array_equal(weighted["noad.index"], out["noad.index"])


METRICS = [*_METRICS, "gower"]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("don_class", [None, "g"])
@pytest.mark.parametrize("dist_fun", METRICS)
def test_incomplete_donors_change_nothing(dist_fun, don_class, bad):
    rng = np.random.default_rng(0)
    rec, don = (
        pd.DataFrame(rng.normal(size=(n, 2)), columns=["x", "y"]).assign(
            g=np.arange(n) % 2
        )
        for n in (10, 24)
    )
    broken = don.iloc[:12].copy()
    broken.loc[broken.index % 3 == 0, "x"] = bad
    broken.loc[broken.index % 3 == 1, "y"] = bad
    broken.loc[broken.index % 3 == 2, ["x", "y"]] = bad
    mixed = pd.concat([broken, don.iloc[12:]]).sample(frac=1, random_state=0)
    complete = mixed[np.isfinite(mixed).all(axis=1)]
    assert len(complete) == 12
    for cut_don, k in (("min", None), ("exact", 3), ("k.dist", 1.0)):
        kw = dict(dist_fun=dist_fun, don_class=don_class, cut_don=cut_don, k=k)
        a, b = (
            rand_hotdeck(rec, d, ["x", "y"], random_state=1, **kw)
            for d in (mixed, complete)
        )
        pd.testing.assert_frame_equal(a["mtc.ids"], b["mtc.ids"])
        pd.testing.assert_frame_equal(a["sum.dist"], b["sum.dist"])
        np.testing.assert_array_equal(a["noad"], b["noad"])
    if dist_fun == "gower" or np.isnan(bad):  # nnd_hotdeck fills in NaN
        return
    for standardize in (False, True, "if_weighted"):
        for constr_alg in (None, "hungarian"):
            a, b = (
                nnd_hotdeck(
                    rec,
                    d,
                    ["x", "y"],
                    dist_fun=dist_fun,
                    don_class=don_class,
                    don_weights=1 + d.index % 5,
                    standardize=standardize,
                    constr_alg=constr_alg,
                    random_state=0,
                )
                for d in (mixed, complete)
            )
            pd.testing.assert_frame_equal(a["mtc.ids"], b["mtc.ids"])
            np.testing.assert_allclose(a["dist.rd"], b["dist.rd"], rtol=1e-12)


@pytest.mark.parametrize("cut_don, k", [("rot", None), ("span", 1 / 3)])
def test_shares_of_donors_count_incomplete_ones(cut_don, k):
    """As in R, both rules set their number from all 9 donors, not the 4 usable."""
    rec = pd.DataFrame({"x": [0.0]})
    don = pd.DataFrame({"x": [np.nan] * 5 + [4.0, 3.0, 2.0, 1.0]})
    kw = dict(cut_don=cut_don, k=k, random_state=0)
    assert rand_hotdeck(rec, don, match_vars=["x"], **kw)["noad"].tolist() == [3]


@SETTINGS
@given(st.data())
@pytest.mark.filterwarnings("ignore:Missing values", "ignore:don_weights has no")
def test_donors_with_an_infinite_value_change_nothing(data):
    """Nor do their other values or their weights, where the rest have gaps."""
    cell = st.sampled_from([np.nan, -2.0, 0.0, 0.7, 1.1, 1.5])  # sums must round
    row, weight = st.tuples(cell, cell), st.sampled_from([1.0, 1.0, 2.0])
    rec = data.draw(st.lists(row, min_size=1, max_size=4)) + [(0.0, 0.0)]
    don = data.draw(st.lists(row, min_size=1, max_size=5))
    broken = data.draw(
        st.lists(
            st.tuples(st.sampled_from([np.inf, -np.inf]), st.floats(-1e3, 1e3)),
            min_size=1,
            max_size=3,
        )
    )
    broken = [r if data.draw(st.booleans()) else r[::-1] for r in broken]
    places = data.draw(st.permutations([True] * len(don) + [False] * len(broken)))
    kept, left_out = iter(don), iter(broken)
    rows = [next(kept) if usable else next(left_out) for usable in places]
    rec, mixed = (pd.DataFrame(x, columns=["x", "y"]) for x in (rec, rows))
    equal = data.draw(st.booleans())
    mixed["w"] = [
        1.0 if usable and equal else data.draw(weight if usable else st.floats(0, 9))
        for usable in places
    ]
    kw = dict(
        dist_fun=data.draw(st.sampled_from(["euclidean", "manhattan", "cosine"])),
        standardize=data.draw(st.sampled_from([False, True, "if_weighted"])),
        tie_break=data.draw(st.sampled_from(["first", "random"])),
        random_state=0,
    )
    if data.draw(st.booleans()):
        kw.update(constr_alg="hungarian", k=len(rec))
    a, b = (
        nnd_hotdeck(rec, d, ["x", "y"], don_weights=d["w"], **kw)
        for d in (mixed, mixed[places])
    )
    pd.testing.assert_frame_equal(a["mtc.ids"], b["mtc.ids"])
    np.testing.assert_array_equal(a["dist.rd"], b["dist.rd"])
    np.testing.assert_array_equal(mixed.index[a["noad.index"]], a["mtc.ids"]["don.id"])


@pytest.mark.parametrize("extra", [0, 1, 3])
@pytest.mark.filterwarnings("ignore:Missing values")
def test_infinite_donors_do_not_change_how_the_mean_rounds(extra):
    """The mean is 1.0 but for rounding, between donors at 0.9 and 1.1."""
    rec = pd.DataFrame({"x": [np.nan], "y": [0.0]})
    don = pd.DataFrame({"x": [0.7, 1.1, 1.5, 1.6, 0.9, 0.2], "y": 0.0})
    don = pd.concat([don, pd.DataFrame({"x": [np.inf] * extra, "y": 123.0})])
    out = nnd_hotdeck(rec, don, ["x", "y"], tie_break="first")
    assert out["noad.index"].tolist() == [1]


@pytest.mark.parametrize("donors", [[np.nan, 1e308], [1e308, np.nan]])
@pytest.mark.parametrize(
    "kw", [{}, {"standardize": True}, {"constr_alg": "hungarian", "k": 2}]
)
@pytest.mark.parametrize("tie_break", ["first", "random"])
@pytest.mark.filterwarnings("ignore:Missing values", "ignore:overflow")
def test_a_mean_too_large_to_represent_raises(donors, kw, tie_break):
    """It would fill the gap with infinity, and that donor could then be chosen."""
    rec, don = pd.DataFrame({"x": [1e308]}), pd.DataFrame({"x": donors})
    with pytest.raises(ValueError, match="mean of a matching variable"):
        nnd_hotdeck(rec, don, ["x"], tie_break=tie_break, **kw)


@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.filterwarnings("ignore:Missing values")
def test_infinite_donors_do_not_change_a_digit(gaps):
    """Nor through the arrays' memory order, which sets how NumPy rounds sums."""
    for seed in range(20):
        rng = np.random.default_rng(seed)
        rec, don = (
            pd.DataFrame(rng.normal(size=(30, 2)), columns=["x", "y"]) for _ in "ab"
        )
        if gaps:
            rec.loc[:5, "x"] = don.loc[:5, "y"] = np.nan
        don.loc[29, "x"] = np.inf
        with_it, without = (
            nnd_hotdeck(rec, d, ["x", "y"], standardize=True) for d in (don, don[:29])
        )
        np.testing.assert_array_equal(with_it["dist.rd"], without["dist.rd"])


@pytest.mark.parametrize("dist_fun", [m for m in _METRICS if m != "cosine"])
@pytest.mark.parametrize("scale", [1.0, 1e-150, 1e150])
def test_values_of_very_different_sizes(dist_fun, scale):
    """The nearest donor is the nearest, though another is 1e200 times as far."""
    sizes = np.array([1e-100, 1e-60, 1.0, 1e60, 1e100]) * scale
    rng = np.random.default_rng(0)
    for _ in range(40):
        rec, don = (
            pd.DataFrame({"x": rng.integers(-3, 4, n) * rng.choice(sizes, n)})
            for n in (6, 8)
        )
        if len(set(rec["x"]) | set(don["x"])) == 1:
            continue
        gaps = np.abs(np.subtract.outer(rec["x"].to_numpy(), don["x"].to_numpy()))
        nearest = gaps.min(axis=1)
        out = nnd_hotdeck(rec, don, ["x"], dist_fun=dist_fun)
        chosen = gaps[np.arange(6), out["noad.index"]]
        np.testing.assert_allclose(chosen, nearest, rtol=1e-14, atol=0)
        rounding = 1e-14 if dist_fun == "mahalanobis" else 0
        ties = np.isclose(gaps, nearest[:, None], rtol=rounding, atol=0).sum(axis=1)
        np.testing.assert_array_equal(out["noad"], ties)
        if dist_fun != "mahalanobis":
            np.testing.assert_allclose(out["dist.rd"], nearest, rtol=1e-14, atol=0)


@pytest.mark.parametrize("far", [1e-200, 1e200, 1e300])
@pytest.mark.parametrize("size", [1e-200, 1.0, 1e200])
def test_standardizing_ignores_how_far_out_weight_zero_is(size, far):
    """Only records with a positive weight set the scale."""
    rec = pd.DataFrame({"x": np.array([0.0, 3.0]) * size})
    don = pd.DataFrame({"x": [1 * size, 4 * size, far]})
    kw = dict(standardize=True, don_weights=[1, 1, 0], constr_alg="hungarian")
    if far / size > 1e308:
        with pytest.raises(ValueError, match="can't be standardized"):
            nnd_hotdeck(rec, don, ["x"], **kw)
        return
    out = nnd_hotdeck(rec, don, ["x"], **kw)
    if far > size:
        assert out["noad.index"].tolist() == [0, 1]
        np.testing.assert_allclose(out["dist.rd"], 1 / np.sqrt(2.5))


def test_a_tiny_variable_without_spread_keeps_its_own_units():
    """As in 0.1.0, which could not square values this small."""
    rec = pd.DataFrame({"x": [0.0], "y": [1e-200]})
    don = pd.DataFrame({"x": [9.0, 0.0], "y": [1e-200, 3e-200]})
    out = nnd_hotdeck(rec, don, ["x", "y"], don_weights=[1, 0], standardize=True)
    assert out["noad.index"].tolist() == [1]
    np.testing.assert_allclose(out["dist.rd"], 2e-200, rtol=1e-12)


@pytest.mark.parametrize("far", [1.0, 1e100, 1e200, 1e300])
@pytest.mark.parametrize("units", [1e-300, 1e-200, 1.0, 1e150])
@pytest.mark.parametrize("value", [0.0, 1.0])
def test_a_weight_zero_outlier_does_not_stop_standardizing(units, far, value):
    """Only the outlier differs, so the variable keeps its own units."""
    x = value * units
    rec, don = pd.DataFrame({"x": [x]}), pd.DataFrame({"x": [x, x + far, x - far]})
    out = nnd_hotdeck(rec, don, ["x"], don_weights=[1, 0, 0], standardize=True)
    assert out["noad.index"].tolist() == [0] or x + far == x
    assert out["dist.rd"].tolist() == [0.0]


def test_standardizing_needs_a_positive_weight():
    x = pd.DataFrame({"x": [0.0, 1.0]})
    with pytest.raises(ValueError, match="every weight is zero"):
        nnd_hotdeck(
            x, x, ["x"], rec_weights=[0, 0], don_weights=[0, 0], standardize=True
        )


def test_infinite_values_stay_out_of_the_column_means():
    rec = pd.DataFrame({"x": [np.nan, 1.0]})
    don = pd.DataFrame({"x": [np.inf, 3.0, 2.0]})
    with pytest.warns(UserWarning, match="column means"):
        out = nnd_hotdeck(rec, don, ["x"])
    assert out["noad.index"].tolist() == [2, 2]
    assert out["dist.rd"].tolist() == [0, 1]  # the mean of 1, 3 and 2 is 2


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("prior, k", [("uniform", 3), ("distance_weighted", None)])
def test_bayesian_match_gives_incomplete_donors_no_weight(prior, k, bad):
    rec = pd.DataFrame({"x": [1.0, 2.0]})
    don = pd.DataFrame({"x": [bad, 2.0, 1.0], "z": [9.0, 2.0, 1.0]})
    kw = dict(prior=prior, k_neighbors=k, n_samples=5)
    a, b = (bayesian_match(rec, d, ["x"], "z", **kw) for d in (don, don.iloc[1:]))
    assert (a["donor_weights"][:, 0] == 0).all()
    np.testing.assert_allclose(a["donor_weights"][:, 1:], b["donor_weights"])
    with pytest.raises(ValueError, match="no donor at a defined distance"):
        bayesian_match(don, don.iloc[:1], ["x"], "z", **kw)
    same = pd.DataFrame({"x": [1.0, 1.0], "z": [1.0, 2.0]})
    out = bayesian_match(same, same, ["x"], "z", prior="distance_weighted")
    np.testing.assert_allclose(out["donor_weights"], 0.5)


@pytest.mark.parametrize("dist_fun", ["euclidean", "mahalanobis"])
def test_bayesian_match_weighs_donors_that_are_all_far_away(dist_fun):
    """Next to the median distance, both are too far for their weights to be stored."""
    rec = pd.DataFrame({"x": [0.0, 0.0, 0.0, 1e6]})
    don = pd.DataFrame({"x": [1.0, 2.0], "z": [1.0, 2.0]})
    kw = dict(prior="distance_weighted", dist_fun=dist_fun, n_samples=5)
    weights = bayesian_match(rec, don, ["x"], "z", **kw)["donor_weights"]
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    near, far = np.exp(-1 / 2), np.exp(-2 / 2)  # the median distance is 2
    np.testing.assert_allclose(weights[0], np.array([near, far]) / (near + far))
    np.testing.assert_allclose(weights[3], np.array([far, near]) / (near + far))


@pytest.mark.parametrize("dist_fun", METRICS)
def test_recipients_without_a_usable_donor_raise(dist_fun):
    rec, don = pd.DataFrame({"x": [1.0, np.inf]}), pd.DataFrame({"x": [1.0, 2.0]})
    with pytest.raises(ValueError, match="1 recipients have no donor at a defined"):
        rand_hotdeck(rec, don, ["x"], dist_fun=dist_fun)
    with pytest.raises(ValueError, match="2 recipients have no donor at a defined"):
        rand_hotdeck(don, rec.iloc[1:], ["x"], dist_fun=dist_fun)


@pytest.mark.parametrize("power", [-1000, -550, 550, 1000])
@pytest.mark.parametrize("standardize", [False, True])
@pytest.mark.parametrize("dist_fun", METRICS)
def test_the_scale_of_the_data_does_not_matter(dist_fun, standardize, power):
    """Squares of data this large or small overflow or vanish. Distances don't."""
    rng = np.random.default_rng(0)
    rec, don = (
        pd.DataFrame(rng.normal(size=(n, 2)), columns=["x", "y"]) for n in (20, 30)
    )
    big_rec, big_don = np.ldexp(rec, power), np.ldexp(don, power)
    if dist_fun == "gower":
        match, kw = rand_hotdeck, dict(cut_don="min")
    else:
        match, kw = nnd_hotdeck, dict(standardize=standardize)
    a = match(rec, don, ["x", "y"], dist_fun=dist_fun, **kw)
    b = match(big_rec, big_don, ["x", "y"], dist_fun=dist_fun, **kw)
    np.testing.assert_array_equal(a["noad.index"], b["noad.index"])
    np.testing.assert_array_equal(a["noad"], b["noad"])
    if dist_fun != "gower":
        with_scale = dist_fun not in ("cosine", "mahalanobis") and not standardize
        expected = np.ldexp(a["dist.rd"], power if with_scale else 0)
        np.testing.assert_array_equal(b["dist.rd"], expected)


@pytest.mark.parametrize("match", [nnd_hotdeck, rand_hotdeck])
@pytest.mark.parametrize("dist_fun", ["euclidean", "manhattan"])
def test_distances_that_overflow_raise(match, dist_fun):
    """They would all be infinite, and so tied."""
    rec, don = pd.DataFrame({"x": [-1.7e308]}), pd.DataFrame({"x": [1.7e308, 1.6e308]})
    with pytest.raises(ValueError, match="too large to represent"):
        match(rec, don, ["x"], dist_fun=dist_fun)


def test_cosine_distance_to_an_all_zero_record_follows_r():
    """R gives 1 from any other record, and 0 between two all-zero records."""
    don = pd.DataFrame({"x": [0.0, -3.0, 5.0]})
    for x, noad, dist in ((0.0, [0], 0.0), (2.0, [2], 0.0), (-2.0, [1], 0.0)):
        out = nnd_hotdeck(pd.DataFrame({"x": [x]}), don, ["x"], dist_fun="cosine")
        assert out["noad.index"].tolist() == noad
        np.testing.assert_allclose(out["dist.rd"], dist, atol=1e-15)
    out = nnd_hotdeck(
        pd.DataFrame({"x": [2.0]}), don.iloc[:2], ["x"], dist_fun="cosine"
    )
    assert out["noad.index"].tolist() == [0] and out["dist.rd"].tolist() == [1.0]


BIG = 2**60  # BIG and BIG + 1 are the same float
CLASSES = {
    "int64": ([BIG], [BIG + 1, BIG], "int64", "int64"),
    "Int64 with a missing donor class": ([BIG], [BIG + 1, BIG, None], "int64", "Int64"),
    "Int64 to int64": ([BIG], [BIG + 1, BIG], "Int64", "int64"),
    "int64 to float": ([BIG + 1], [BIG, BIG + 1], "int64", "object"),
    "UInt64": ([2**64 - 2], [2**64 - 1, 2**64 - 2, None], "UInt64", "UInt64"),
    "sparse": ([BIG], [BIG + 1, BIG], "Sparse[int64]", "Sparse[int64]"),
    "category": ([BIG], [BIG + 1, BIG, None], "category", "category"),
    "category to string": (["b"], ["a", "b"], "category", "object"),
    "string": (["b"], ["a", "b", None], "string", "str"),
    "time": (
        [pd.Timestamp("2020-01-02")],
        [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02"), pd.NaT],
        "datetime64[ns]",
        "datetime64[ns]",
    ),
    "boolean": ([True], [False, True, None], "boolean", "boolean"),
}


# Each function that takes donation classes, matching on x within classes g
EVERY_HOTDECK = {
    "nnd": lambda rec, don: nnd_hotdeck(rec, don, ["x"], "g"),
    "nnd constrained": lambda rec, don: nnd_hotdeck(
        rec, don, ["x"], "g", constr_alg="hungarian"
    ),
    "rand": lambda rec, don: rand_hotdeck(rec, don, ["x"], "g"),
    "rand without distances": lambda rec, don: rand_hotdeck(rec, don, don_class="g"),
    "rank": lambda rec, don: rank_nnd_hotdeck(rec, don, "x", don_class="g"),
    "mi bootstrap": lambda rec, don: mi_matching.mi_nnd_hotdeck(
        rec, don, ["x"], m=1, don_class="g", method="bootstrap"
    )[0],
    "mi noise": lambda rec, don: mi_matching.mi_nnd_hotdeck(
        rec, don, ["x"], m=1, don_class="g", method="noise"
    )[0],
}


@pytest.mark.parametrize("hotdeck", EVERY_HOTDECK)
@pytest.mark.parametrize("name", CLASSES)
def test_donation_classes_are_compared_exactly(name, hotdeck):
    rec_g, don_g, rec_type, don_type = CLASSES[name]
    rec = pd.DataFrame({"x": [0.0], "g": pd.Series(rec_g, dtype=rec_type)})
    # The donor of the right class, at position 1, is never the closest.
    don = pd.DataFrame({"x": [0.0, 9.0, 0.0][: len(don_g)]})
    don["g"] = pd.Series(don_g, dtype=don_type)
    assert EVERY_HOTDECK[hotdeck](rec, don)["noad.index"].tolist() == [1]


@pytest.mark.parametrize("hotdeck", EVERY_HOTDECK)
@pytest.mark.parametrize("missing", [None, np.nan, pd.NA, pd.NaT])
def test_recipients_need_a_donation_class(missing, hotdeck):
    rec = pd.DataFrame({"x": [0.0, 1.0], "g": pd.Series(["a", missing], dtype=object)})
    don = pd.DataFrame({"x": [0.0, 1.0], "g": pd.Series(["a", missing], dtype=object)})
    with pytest.raises(ValueError, match="1 recipients have a missing 'g'"):
        EVERY_HOTDECK[hotdeck](rec, don)
    complete = EVERY_HOTDECK[hotdeck](rec.iloc[:1], don)
    assert complete["noad.index"].tolist() == [0]


def _exact_mahalanobis(rec, don):
    """Mahalanobis distances from exact rational arithmetic."""
    data = [[Fraction(v) for v in row] for row in np.vstack([rec, don]).tolist()]
    n, p = len(data), len(data[0])
    means = [sum(column) / n for column in zip(*data)]
    data = [[v - m for v, m in zip(row, means)] for row in data]
    cov = [
        [sum(row[i] * row[j] for row in data) / (n - 1) for j in range(p)]
        for i in range(p)
    ]

    def quadratic(diff):
        """diff' cov^-1 diff, by elimination (cov is positive definite)."""
        rows, total = [c + [d] for c, d in zip(cov, diff)], Fraction(0)
        for i in range(p):
            total += rows[i][p] ** 2 / rows[i][i]
            for j in range(i + 1, p):
                f = rows[j][i] / rows[i][i]
                rows[j] = [b - f * a for a, b in zip(rows[i], rows[j])]
        return total

    rec, don = data[: len(rec)], data[len(rec) :]
    return [
        [math.sqrt(quadratic([a - b for a, b in zip(r, d)])) for d in don] for r in rec
    ]


@pytest.mark.parametrize("match", [nnd_hotdeck, rand_hotdeck])
@pytest.mark.parametrize("gap", [1.0, 1e-3, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-12, 0.0])
def test_mahalanobis_is_accurate_or_raises(gap, match):
    """
    As ``y`` nears a copy of ``x``, up to where they are collinear.

    The cut-off, about 1.5e-8, applies to the ratio of the smallest singular value
    to the largest: 2e-8 or more here at a gap of 1e-7, and 6e-9 or less at 1e-8.
    """
    names = ["x", "y", "z"]
    kw = dict(dist_fun="mahalanobis")
    if match is rand_hotdeck:
        kw["cut_don"] = "min"
    raised = 0
    for seed in range(5):
        x = np.random.default_rng(seed).normal(size=(9, 3)) * [1, 1, 1e-6]
        x[:, 1] = x[:, 0] + gap * x[:, 1]
        rec, don = x[:4], x[4:]
        frames = [pd.DataFrame(a, columns=names) for a in (rec, don)]
        try:
            out = match(*frames, names, **kw)
        except ValueError as error:
            assert "collinear" in str(error)
            raised += 1
            continue
        exact = np.array(_exact_mahalanobis(rec, don))
        np.testing.assert_array_equal(out["noad.index"], exact.argmin(axis=1))
        found = out["dist.rd"] if "dist.rd" in out else out["sum.dist"]["dist.rd"]
        np.testing.assert_allclose(found, exact.min(axis=1), rtol=1e-6)
    assert raised == (0 if gap >= 1e-7 else 5)


def test_mahalanobis_near_collinear_example():
    """The second review's case: the first donor is the farthest, not a match."""
    rec = pd.DataFrame({"x": [0.0], "y": [0.0]})
    don = pd.DataFrame({"x": [2e-7, 1.0, -1.0], "y": [-2e-7, 1.0, -1.0]})
    out = nnd_hotdeck(rec, don, ["x", "y"], dist_fun="mahalanobis")
    assert out["noad.index"][0] in (1, 2) and out["noad"].tolist() == [2]
    np.testing.assert_allclose(out["dist.rd"], math.sqrt(1.5))


def test_mahalanobis_keeps_exact_ties_and_exact_matches():
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(size=(50, 3)), columns=list("xyz"))
    out = nnd_hotdeck(data, data, list("xyz"), dist_fun="mahalanobis")
    np.testing.assert_array_equal(out["noad.index"], np.arange(50))
    assert (out["dist.rd"] == 0).all() and (out["noad"] == 1).all()
    # Donors on opposite sides of the recipient are equally far.
    step = pd.DataFrame(rng.normal(size=(1, 3)) / 3, columns=list("xyz"))
    pair = pd.concat([step, -step, 5 * data])
    rec = pd.DataFrame(np.zeros((1, 3)), columns=list("xyz"))
    out = nnd_hotdeck(rec, pair, list("xyz"), dist_fun="mahalanobis")
    assert out["noad"].tolist() == [2] and out["noad.index"][0] in (0, 1)


def test_mahalanobis_ties_survive_rounding():
    """Donors at the same distance tie, though the arithmetic rounds differently."""
    kw = dict(dist_fun="mahalanobis")
    rec = pd.DataFrame(np.zeros((20, 2)), columns=["x", "y"])
    don = pd.DataFrame({"x": [1.0, 0.0], "y": [0.0, 1.0]})
    out = nnd_hotdeck(rec, don, ["x", "y"], don_weights=[1, 0], **kw)
    assert (out["noad"] == 2).all() and (out["noad.index"] == 0).all()
    drawn = rand_hotdeck(rec, don, ["x", "y"], cut_don="min", **kw)
    assert (drawn["noad"] == 2).all()
    # With one more record than variables, all are equally far from each other.
    for seed in range(50):
        x = np.random.default_rng(seed).normal(size=(5, 4))
        rec, don = (pd.DataFrame(a, columns=list("abcd")) for a in (x[:1], x[1:]))
        assert nnd_hotdeck(rec, don, list("abcd"), **kw)["noad"].tolist() == [4]


@pytest.mark.parametrize("gap, tied", [(2.0**-24, 2), (2.0**-10, 1)])
def test_mahalanobis_ties_have_a_documented_margin(gap, tied):
    """Donors 0 and 1 differ by gap**2, relatively: as little as rounding, or more."""
    rec = pd.DataFrame({"x": [0.0], "y": [0.0]})
    don = pd.DataFrame({"x": [1.0, 1, -2, 0, 0], "y": [gap, 0, 0, 2, -2]})
    kw = dict(dist_fun="mahalanobis", tie_break="first")
    out = nnd_hotdeck(rec, don, ["x", "y"], **kw)
    assert out["noad"].tolist() == [tied]
    assert out["noad.index"].tolist() == [2 - tied]


@pytest.mark.parametrize("constant", [0.0, 0.1, 1e22, -1e-300])
@pytest.mark.parametrize("units", [1e-200, 1e-9, 1e-4, 1.0, 1e6, 1e200])
@pytest.mark.parametrize("match", [nnd_hotdeck, rand_hotdeck])
def test_mahalanobis_ignores_units_and_constant_variables(units, match, constant):
    rng = np.random.default_rng(0)
    rec, don = (
        pd.DataFrame(rng.normal(size=(40, 2)), columns=["x", "y"]) for _ in "ab"
    )
    kw = dict(dist_fun="mahalanobis", random_state=0)
    base = match(rec, don, ["x", "y"], **kw)
    scaled = [f.assign(y=f["y"] * units, same=constant) for f in (rec, don)]
    out = match(*scaled, ["x", "y", "same"], **kw)
    np.testing.assert_array_equal(out["noad.index"], base["noad.index"])


def test_constrained_matching_stops_when_defined_distances_run_out():
    rec = pd.DataFrame({"x": [1.0, 2.0]})
    don = pd.DataFrame({"x": [np.inf, 1.0]})
    with pytest.raises(ValueError, match="2 recipients but 1 donors"):
        nnd_hotdeck(rec, don, ["x"], constr_alg="hungarian")


@pytest.mark.parametrize(
    "cut_don, k",
    [
        *[("exact", k) for k in (-1, 0, 1.5, np.nan, np.inf)],
        *[("span", k) for k in (-0.5, 0, np.nan, np.inf)],
        *[("k.dist", k) for k in (-1, np.nan)],
    ],
)
def test_rand_hotdeck_checks_the_cut(cut_don, k):
    rec, don = pd.DataFrame({"x": [0.0]}), pd.DataFrame({"x": [0.0, np.nan, 1.0]})
    with pytest.raises(ValueError, match="out of range"):
        rand_hotdeck(rec, don, ["x"], cut_don=cut_don, k=k)


@pytest.mark.parametrize("cut", [("rot", None), ("min", None), ("exact", 3)])
@pytest.mark.parametrize("don_class", [None, "g"])
def test_rand_hotdeck_leaves_out_donors_with_missing_values(cut, don_class):
    cut_don, k = cut
    don = pd.DataFrame({"x": [np.nan, 1.0, np.nan, 2.0], "g": 1})
    kw = dict(cut_don=cut_don, k=k, don_class=don_class)
    for seed in range(20):
        rec = pd.DataFrame({"x": [1.0], "g": 1})
        out = rand_hotdeck(rec, don, ["x"], random_state=seed, **kw)
        assert out["noad.index"][0] in (1, 3)
    with pytest.raises(ValueError, match="no donor at a defined distance"):
        rand_hotdeck(pd.DataFrame({"x": [np.nan], "g": 1}), don, ["x"], **kw)


def test_options_are_checked_not_replaced():
    rec = pd.DataFrame({"x": [0.0], "": ["a"]})
    don = pd.DataFrame({"x": [0.0, 1.0], "": ["b", "a"]})
    # An empty string is a column name like any other.
    assert nnd_hotdeck(rec, don, ["x"], don_class="")["noad.index"].tolist() == [1]
    with pytest.raises(ValueError, match="constr_alg"):
        nnd_hotdeck(rec, don, ["x"], k=1, constr_alg="Hungarina")
    with pytest.raises(ValueError, match="k must be at least 1"):
        nnd_hotdeck(rec, don, ["x"], k=0, constr_alg="hungarian")
    with pytest.raises(ValueError, match="match_vars"):
        nnd_hotdeck(rec, don, [])
    for bad in ([-1.0, 1.0], [np.nan, 1.0], [np.inf, 1.0]):
        with pytest.raises(ValueError, match="finite and not negative"):
            nnd_hotdeck(rec, don, ["x"], don_weights=bad)
    x_rec, x_don = rec[["x"]], don[["x"]]
    for match in (
        lambda: nnd_hotdeck(x_rec, x_don, ["x"], dist_fun="euclidian"),
        lambda: rand_hotdeck(x_rec, x_don, ["x"], dist_fun="euclidian"),
        lambda: ot_hotdeck(x_rec, x_don, ["x"], dist_fun="euclidian"),
        lambda: weighted_distance(x_rec, x_don, [1], [1, 1], dist_fun="euclidian"),
        lambda: mi_matching.mi_nnd_hotdeck(x_rec, x_don, ["x"], dist_fun="euclidian"),
        lambda: bayesian_match(x_rec, x_don, ["x"], ["x"], dist_fun="euclidian"),
    ):
        with pytest.raises(ValueError, match="dist_fun"):
            match()


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "i4", "u4", "Int64", "Float32"])
def test_rank_hotdeck_counts_only_exact_ties(dtype):
    """The weights' type doesn't matter: float32 can't hold 1e9 + 1."""
    rec = pd.DataFrame({"x": [0.0], "w": pd.Series([1], dtype=dtype)})
    don = pd.DataFrame({"x": [0.0, 1.0], "w": pd.Series([10**9, 1], dtype=dtype)})
    out = rank_nnd_hotdeck(rec, don, "x", weight_rec="w", weight_don="w")
    assert out["noad.index"].tolist() == [1]
    assert out["dist.rd"].tolist() == [0.0]
    assert out["noad"].tolist() == [1]


@pytest.mark.parametrize("dtype", ["f8", "i8", "u8", "Int64", "object"])
def test_rank_hotdeck_adds_up_large_weights_exactly(dtype):
    """As floats, 2**53 + 1 is 2**53, and every donor would tie."""
    rec = pd.DataFrame({"x": [1]})
    for big in (2**53, 2**62):
        w = pd.Series([1, big, 1], dtype=dtype)
        don = pd.DataFrame({"x": [2, 0, 1], "w": w})
        out = rank_nnd_hotdeck(rec, don, "x", weight_don="w")
        nearest = np.array([1.0, big / (big + 2), (big + 1) / (big + 2)]) == 1
        assert out["noad"].tolist() == [nearest.sum()]
        assert nearest[out["noad.index"][0]] and out["dist.rd"].tolist() == [0.0]


@pytest.mark.parametrize("weights", [["1.0", "2.0"], ["1", "2"], ["1.5", "2.5"]])
@pytest.mark.parametrize("make", [str, Decimal])
def test_rank_hotdeck_takes_weights_that_are_not_floats(weights, make):
    rec = pd.DataFrame({"x": [1, 2]})
    don = pd.DataFrame({"x": [1, 2], "w": [make(w) for w in weights]})
    out, floats = (
        rank_nnd_hotdeck(rec, don.assign(w=w), "x", weight_don="w")
        for w in (don["w"], [float(w) for w in weights])
    )
    assert out["noad.index"].tolist() == floats["noad.index"].tolist()
    assert out["dist.rd"].tolist() == floats["dist.rd"].tolist()


@pytest.mark.parametrize("make", [int, str, Decimal, lambda w: f"{w}.0"])
def test_rank_hotdeck_adds_up_large_weights_exactly_whatever_their_type(make):
    """As floats, both weights are 2**54, and the donors would tie."""
    rec = pd.DataFrame({"x": [1, 2], "w": [3, 1]})
    don = pd.DataFrame({"x": [1, 2]})
    don["w"] = pd.Series([make(2**54 - 1), make(2**54 + 2)], dtype=object)
    out = rank_nnd_hotdeck(rec, don, "x", weight_rec="w", weight_don="w")
    assert out["noad.index"][0] == 1 and out["noad"][0] == 1


_WEIGHT_COLUMNS = {
    **{
        dtype: lambda v, dtype=dtype: pd.Series(v).astype(dtype)
        for dtype in ("int8", "uint64", "Int64", "float32", "Float64", "category")
    },
    "bool": lambda v: pd.Series([w == 1 for w in v]),
    "boolean": lambda v: pd.Series([w == 1 for w in v], dtype="boolean"),
    "string": lambda v: pd.Series([str(w) for w in v], dtype="string"),
    "category of text": lambda v: pd.Series([str(w) for w in v], dtype="category"),
    "bytes": lambda v: pd.Series([str(w).encode() for w in v]),
    "Decimal": lambda v: pd.Series([Decimal(w) for w in v]),
    "Fraction": lambda v: pd.Series([Fraction(w) for w in v]),
    "mixed": lambda v: pd.Series(
        [f(w) for f, w in zip((str, np.int64, float, np.float32), v)], dtype=object
    ),
}


@pytest.mark.parametrize("kind", _WEIGHT_COLUMNS)
@pytest.mark.parametrize("weights", [[1, 1, 1, 1], [0, 1, 1, 0], [3, 1, 2, 5]])
def test_rank_hotdeck_takes_weights_of_any_type(kind, weights):
    column = _WEIGHT_COLUMNS[kind](weights)
    as_int = column.astype(int) if "bool" in kind else pd.Series(weights)
    rec = pd.DataFrame({"x": [1, 2, 3, 4], "w": column})
    don = pd.DataFrame({"x": [1, 3, 5, 7], "w": column[::-1].reset_index(drop=True)})
    got = rank_nnd_hotdeck(rec, don, "x", weight_rec="w", weight_don="w")
    rec["w"], don["w"] = as_int, as_int[::-1].reset_index(drop=True)
    want = rank_nnd_hotdeck(rec, don, "x", weight_rec="w", weight_don="w")
    for key in ("noad.index", "noad", "dist.rd"):
        np.testing.assert_array_equal(got[key], want[key])


@pytest.mark.parametrize("make", [str, Decimal])
def test_rank_hotdeck_rounds_weights_that_read_as_whole_numbers(make):
    """The first weight is 1.0 as a float. Cut off instead, it would be 0."""
    don = pd.DataFrame({"x": [1, 2], "w": [make("0." + "9" * 20), make("1")]})
    got, want = (
        rank_nnd_hotdeck(pd.DataFrame({"x": [1, 2]}), d, "x", weight_don="w")
        for d in (don, don.assign(w=1))
    )
    np.testing.assert_array_equal(got["noad.index"], want["noad.index"])
    np.testing.assert_array_equal(got["dist.rd"], want["dist.rd"])


@pytest.mark.parametrize("ordered", [True, False])
def test_rank_hotdeck_ranks_categories_in_their_order(ordered):
    """Not in alphabetical order, where high comes before low."""
    levels = pd.CategoricalDtype(["low", "mid", "high"], ordered=ordered)
    rng = np.random.default_rng(0)
    codes_rec, codes_don = rng.integers(0, 3, 9), rng.integers(0, 3, 12)
    a, b = (
        rank_nnd_hotdeck(*(pd.DataFrame({"x": make(c)}) for c in sides), "x")
        for sides in [(codes_rec, codes_don)]
        for make in (pd.Series, lambda c: pd.Categorical.from_codes(c, dtype=levels))
    )
    for name in ("noad.index", "dist.rd", "noad"):
        np.testing.assert_array_equal(a[name], b[name])


def test_rank_hotdeck_checks_its_columns():
    rec = pd.DataFrame({"x": [0.0]})
    don = pd.DataFrame({"x": [0.0, np.nan], "w": [1.0, np.nan], "zero": 0.0})
    with pytest.raises(ValueError, match="must not have missing values"):
        rank_nnd_hotdeck(rec, don, "x")
    don["x"] = 1.0
    with pytest.raises(ValueError, match="w must be finite"):
        rank_nnd_hotdeck(rec, don, "x", weight_don="w")
    with pytest.raises(ValueError, match="must not all be zero"):
        rank_nnd_hotdeck(rec, don, "x", weight_don="zero")


@pytest.mark.parametrize("name", ["don_weights", "w_don"])
@pytest.mark.parametrize("don_class", [None, "g"])
@pytest.mark.filterwarnings("ignore:w_don is deprecated")
def test_mi_bootstrap_keeps_each_donors_weight(monkeypatch, name, don_class):
    rng = np.random.default_rng(0)
    don = pd.DataFrame({"x": 0.0, "g": np.tile([0, 1], 6), "w": rng.uniform(1, 2, 12)})
    rec = pd.DataFrame({"x": np.zeros(4), "g": [0, 1, 0, 1]})
    seen = []

    def spy(*, data_don, **kwargs):
        seen.append(kwargs[name])
        np.testing.assert_array_equal(kwargs[name], data_don["w"])
        return nnd_hotdeck(data_don=data_don, **kwargs)

    monkeypatch.setattr(mi_matching, "nnd_hotdeck", spy)
    kw = {name: don["w"], "don_class": don_class}
    mi_matching.mi_nnd_hotdeck(rec, don, ["x"], m=3, seed=0, **kw)
    assert len(seen) == 3
    assert not np.array_equal(seen[0], seen[1])


def test_mi_random_state_is_one_stream():
    """An integer seeds all m matches once, not each of them alike."""
    don, rec = pd.DataFrame({"x": np.zeros(50)}), pd.DataFrame({"x": np.zeros(30)})
    a, b = (
        mi_matching.mi_nnd_hotdeck(rec, don, ["x"], m=2, seed=0, random_state=1)
        for _ in range(2)
    )
    for i in range(2):
        np.testing.assert_array_equal(a[i]["noad.index"], b[i]["noad.index"])
    stream = np.random.default_rng(1)
    c = mi_matching.mi_nnd_hotdeck(rec, don, ["x"], m=2, seed=0, random_state=stream)
    np.testing.assert_array_equal(a[1]["noad.index"], c[1]["noad.index"])


def test_mi_noise_stops_on_what_it_cannot_use():
    rec, don = pd.DataFrame({"x": [1.0]}), pd.DataFrame({"x": [0.0, 1.0]})
    with pytest.raises(ValueError, match="doesn't use"):
        mi_matching.mi_nnd_hotdeck(rec, don, ["x"], method="noise", don_weights=[1, 2])
    don["x"] = [np.inf, 1.0]
    with pytest.raises(ValueError, match="infinite"):
        mi_matching.mi_nnd_hotdeck(rec, don, ["x"], method="noise")


@pytest.mark.parametrize("scale", [1e-300, 1e-160, 1.0, 1e160, 1e300])
@pytest.mark.parametrize("dist_fun", ["manhattan", "minimax", "mahalanobis"])
def test_mi_noise_works_at_any_scale(scale, dist_fun):
    rec = pd.DataFrame({"x": [0.0, 1.0, 1.0], "g": [0, 0, 1]})
    don = pd.DataFrame({"x": [1.0, 0.0, 4.0, 1.0], "g": [0, 0, 1, 1]})
    for frame in (rec, don):
        frame["x"] *= scale
    kw = dict(dist_fun=dist_fun, method="noise", m=1, seed=0)
    for don_class in (None, "g"):
        for noise_scale in (0, 1e-9):
            (out,) = mi_matching.mi_nnd_hotdeck(
                rec, don, ["x"], don_class=don_class, noise_scale=noise_scale, **kw
            )
            np.testing.assert_array_equal(out["dist.rd"], 0)
            assert out["noad.index"].tolist()[0] == 1


@pytest.mark.parametrize("dist_fun", ["cityblock", "Canberra", "sqeuclidean", "dice"])
@pytest.mark.parametrize("noise_scale", [0, 0.1])
def test_mi_noise_takes_scipy_metrics(dist_fun, noise_scale):
    rec, don = pd.DataFrame({"x": [1.0, 5.0]}), pd.DataFrame({"x": [4.0, 1.0, 9.0]})
    kw = dict(method="noise", noise_scale=noise_scale, m=1, seed=0)
    (out,) = mi_matching.mi_nnd_hotdeck(rec, don, ["x"], dist_fun=dist_fun, **kw)
    dist = cdist(rec, don, dist_fun)[[0, 1], out["noad.index"]]
    np.testing.assert_array_equal(out["dist.rd"], dist)
    if noise_scale == 0 and dist_fun != "dice":
        assert out["noad.index"].tolist() == [1, 0]
    # Dice distances are meant for yes-or-no data, and can be negative for other data.
    (out,) = mi_matching.mi_nnd_hotdeck(rec + 9, don, ["x"], dist_fun=dist_fun, **kw)
    assert np.isfinite(out["dist.rd"]).all()
    with pytest.raises(ValueError, match="euclidian"):
        mi_matching.mi_nnd_hotdeck(rec, don, ["x"], dist_fun="euclidian", **kw)


INT64 = st.integers(-(2**63), 2**63 - 1)


@SETTINGS
@given(
    st.lists(INT64, min_size=1, max_size=6, unique=True),
    st.lists(st.booleans(), min_size=1, max_size=8),
    st.data(),
)
def test_create_fused_donates_values_unchanged(z, matched, data):
    """Large integers survive, whether or not some recipients got no donor."""
    n = len(z)
    don = pd.DataFrame(
        {
            "z": np.array(z, dtype="int64"),
            "flag": np.arange(n) % 2 == 0,
            "cat": pd.Categorical([str(i) for i in range(n)]),
            "day": pd.date_range("2020-01-01", periods=n, tz="UTC"),
        },
        index=pd.date_range("1999-01-01", periods=n),
    )
    rec = pd.DataFrame({"x": range(len(matched))})
    picks = [data.draw(st.integers(0, n - 1)) if m else None for m in matched]
    ids = pd.DataFrame(
        {
            "rec.id": rec.index,
            "don.id": [None if p is None else don.index[p] for p in picks],
        }
    )
    cols = ["z", "flag", "cat", "day"]
    fused = create_fused(rec, don, ids, z_vars=cols, dup_x=True, match_vars=["z"])
    for col, source in [*zip(cols, cols), ("z.don", "z")]:
        # As Python objects: NumPy rounds a large integer to compare it to a float.
        expected = don[source].astype(object).tolist()
        for got, pick in zip(fused[col].astype(object).tolist(), picks):
            assert pd.isna(got) if pick is None else got == expected[pick]
        if all(matched):
            assert fused[col].dtype == don[source].dtype


@pytest.mark.parametrize("all_matched", [True, False])
@pytest.mark.parametrize(
    "values",
    [
        pd.Series([2**64 - 1, 1], dtype="uint64"),
        pd.Series([2**60 + 1, 1], dtype="Sparse[int64]"),
        pd.Series([2**60 + 1, None], dtype="Int64"),
        pd.Series([True, False], dtype="Sparse[bool]"),
        pd.Series([0.0, 1.5], dtype=pd.SparseDtype(float, 0.0)),
        pd.Series([2**60 + 1, 2**60], dtype="category"),
        pd.Series(pd.arrays.IntervalArray.from_breaks([2**60, 2**60 + 1, 2**60 + 2])),
        pd.Series(pd.period_range("2020", periods=2, freq="Y")),
        pd.Series([1, 2], dtype="float16"),
        pd.Series([1j, 2]),
        pd.Series(["a", None], dtype="str"),
        pd.Series([2**100, "b"], dtype=object),
    ],
    ids=lambda v: str(v.dtype),
)
def test_create_fused_keeps_values_of_every_type(values, all_matched):
    don, rec = pd.DataFrame({"z": values}), pd.DataFrame({"x": [0, 1, 2]})
    picks = [1, 0, 0] if all_matched else [1, 0, None]
    ids = pd.DataFrame({"rec.id": rec.index, "don.id": pd.Series(picks, dtype=object)})
    fused = create_fused(rec, don, ids, ["z"], dup_x=True, match_vars=["z"])
    original = values.astype(object).tolist()
    for col in ("z", "z.don"):
        got = fused[col].astype(object).tolist()
        for value, pick in zip(got, picks):
            wanted = None if pick is None else original[pick]
            assert pd.isna(value) if pd.isna(wanted) else value == wanted
        if all_matched:
            assert fused[col].dtype == values.dtype


def test_create_fused_rejects_names_that_would_overwrite_each_other():
    don = pd.DataFrame({"x": [0.0], "x.don": [42], "z": [1]})
    rec = pd.DataFrame({"x": [0.0]})
    ids = pd.DataFrame({"rec.id": [0], "don.id": [0]})
    dup = dict(dup_x=True, match_vars=["x"])
    with pytest.raises(ValueError, match=r"overwrite \['x.don'\]"):
        create_fused(rec, don, ids, ["x.don"], **dup)
    with pytest.raises(ValueError, match=r"overwrite \['z'\]"):
        create_fused(rec, don, ids, ["z", "z"])
    once = create_fused(rec, don, ids, ["z"], **dup)
    assert once.iloc[0].tolist() == [0.0, 1, 0.0]
    with pytest.raises(ValueError, match=r"overwrite \['x.don'\]"):
        create_fused(once, don, ids, ["z"], **dup)


@pytest.mark.parametrize("label", [None, np.nan, pd.NaT, pd.NA])
def test_create_fused_rejects_missing_labels(label):
    ids = pd.DataFrame({"rec.id": [0], "don.id": [None]})
    named, unnamed = pd.DataFrame({"z": [1]}), pd.DataFrame({"z": [1]}, index=[label])
    with pytest.raises(ValueError, match="data_don's index has missing labels"):
        create_fused(named, unnamed, ids, z_vars=["z"])
    with pytest.raises(ValueError, match="data_rec's index has missing labels"):
        create_fused(unnamed, named, ids, z_vars=["z"])


def test_create_fused_accepts_tuple_labels():
    index = pd.MultiIndex.from_tuples([("a", 1), ("b", 2)])
    don = pd.DataFrame({"x": [0.0, 5.0], "z": [1, 2]}, index=index)
    rec = pd.DataFrame({"x": [5.0, 0.0]}, index=index)
    m = nnd_hotdeck(rec, don, ["x"])
    assert create_fused(rec, don, m["mtc.ids"], z_vars=["z"])["z"].tolist() == [2, 1]
