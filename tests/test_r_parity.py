"""The hot decks agree with what R's StatMatch returned for the same data.

``data/r_statmatch/`` holds random cases and R's recorded output for them, so
this runs without R. ``run_statmatch.R`` there re-records it.

R draws donors at random among ties, so donors are compared only where one donor
is nearest. Distances, donor-subset statistics, constrained totals and fused
values don't depend on the draw, and are always compared. So are tie counts,
except with cosine and Mahalanobis distance, where rounding can split a tie, and
not the same one in R. For those two, the donors within 1e-9 of the nearest are
counted separately. py-statmatch must count exactly those with Mahalanobis
distance, and otherwise no tie count may be larger.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from statmatch import create_fused, nnd_hotdeck, rand_hotdeck
from statmatch.rank_hotdeck import rank_nnd_hotdeck

DATA = Path(__file__).parent / "data" / "r_statmatch"
CASES = pd.read_csv(DATA / "cases.csv", index_col="case")
REC, DON, R = (pd.read_csv(DATA / f"{name}.csv") for name in ("rec", "don", "r_output"))
CALLS = [tuple(x) for x in R[["call", "by_class"]].drop_duplicates().to_numpy()]
close = dict(rtol=1e-9, atol=1e-12)


def _recorded(call, by_class):
    """Yield each case's inputs with R's rows, in recipient order."""
    rows = R[(R["call"] == call) & (R["by_class"] == by_class)]
    for case, r in rows.groupby("case"):
        rec, don = (f[f["case"] == case].set_index("id") for f in (REC, DON))
        match_vars = list("abc")[: CASES.loc[case, "n_vars"]]
        yield rec, don, match_vars, CASES.loc[case], r.set_index("rec").loc[rec.index]


def _near_ties(rec, don, by_class, option):
    """How many donors are within 1e-9 of each recipient's nearest one."""
    counts = pd.Series(0, index=rec.index)
    for g, r in rec.groupby(rec["g"] if by_class else np.zeros(len(rec))):
        x, y = (f[f["g"] == g] if by_class else f for f in (r, don))
        x, y = (f.drop(columns="g").to_numpy() for f in (x, y))
        if option == "cosine":
            lengths = [np.linalg.norm(a, axis=1, keepdims=True) for a in (x, y)]
            u, v = (a / np.where(n == 0, 1, n) for a, n in zip((x, y), lengths))
            dist = 1 - u @ v.T
            dist[(lengths[0] == 0) & (lengths[1] == 0).T] = 0
        else:
            inverse = np.linalg.inv(np.atleast_2d(np.cov(np.vstack([x, y]).T)))
            diff = x[:, None] - y[None]
            dist = np.sqrt(np.einsum("ijp,pq,ijq->ij", diff, inverse, diff))
        counts[r.index] = (dist <= dist.min(axis=1, keepdims=True) + 1e-9).sum(axis=1)
    return counts.to_numpy()


def test_every_call_was_recorded():
    n = R.groupby(["call", "by_class"])["case"].nunique()
    assert len(n) == 2 * (5 + 5 + 5 + 2 + 1)
    mahalanobis = n.index.get_level_values("call").str.contains("Mahalanobis")
    assert (n[~mahalanobis] == len(CASES)).all()
    # R can't solve a class with too few records for a covariance matrix.
    assert (n[mahalanobis] >= len(CASES) / 2).all()


@pytest.mark.parametrize("call, by_class", CALLS)
def test_matches_r(call, by_class):
    kind, _, option = call.partition(" ")
    don_class = "g" if by_class else None
    compared = 0  # recipients with one nearest donor
    for rec, don, match_vars, case, r in _recorded(call, by_class):
        if kind == "nnd":
            out = nnd_hotdeck(rec, don, match_vars, don_class, option)
            np.testing.assert_allclose(out["dist.rd"], r["dist"], **close)
            near = r["noad"].to_numpy()
            if option in ("cosine", "Mahalanobis"):
                frames = (f[[*match_vars, "g"]] for f in (rec, don))
                near = _near_ties(*frames, by_class, option)
                assert (r["noad"].to_numpy() <= near).all()
                if option == "Mahalanobis":
                    np.testing.assert_array_equal(out["noad"], near)
                assert (1 <= out["noad"]).all() and (out["noad"] <= near).all()
            else:
                np.testing.assert_array_equal(out["noad"], near)
            one = near == 1
            compared += one.sum()
            chosen = out["mtc.ids"]["don.id"].to_numpy()
            np.testing.assert_array_equal(chosen[one], r["don"].to_numpy()[one])
        elif kind == "constrained":
            cap = int(case["cap"])
            out = nnd_hotdeck(
                rec, don, match_vars, don_class, option, k=cap, constr_alg="lpsolve"
            )
            np.testing.assert_allclose(out["dist.rd"].sum(), r["dist"].sum(), **close)
            assert out["mtc.ids"]["don.id"].value_counts().max() <= cap
        elif kind == "rand":
            k = {"exact": int(case["exact"])}.get(option, case.get(option))
            out = rand_hotdeck(
                rec, don, match_vars, don_class, cut_don=option, k=k, weight_don="w"
            )
            np.testing.assert_array_equal(out["noad"], r["noad"])
            stats = out["sum.dist"]
            for name in ("min", "max", "cut"):
                np.testing.assert_allclose(stats[name], r[name], **close)
            # R reports the sample standard deviation, py-statmatch the
            # population one (see docs/methodology.md).
            sizes = don["g"].value_counts().reindex(rec["g"]).to_numpy()
            n = sizes if by_class else np.full(len(rec), len(don))
            many = n > 1
            sample_sd = stats["sd"].to_numpy()[many] * np.sqrt(n[many] / (n[many] - 1))
            np.testing.assert_allclose(sample_sd, r["sd"].to_numpy()[many], **close)
        elif kind == "rank":
            w = "w" if option == "weighted" else None
            out = rank_nnd_hotdeck(
                rec, don, "a", don_class=don_class, weight_rec=w, weight_don=w
            )
            np.testing.assert_allclose(out["dist.rd"], r["dist"], **close)
            np.testing.assert_array_equal(out["noad"], r["noad"])
        else:
            ids = pd.DataFrame({"rec.id": r.index, "don.id": r["don"].to_numpy()})
            fused = create_fused(rec, don, ids, ["z"], True, match_vars)
            np.testing.assert_array_equal(fused["z"], r["dist"])
            np.testing.assert_allclose(fused["a.don"], r["min"], **close)
    if kind == "nnd":
        assert compared >= 50
