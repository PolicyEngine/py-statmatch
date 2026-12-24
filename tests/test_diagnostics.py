"""Tests for diagnostics module."""

import numpy as np
import pandas as pd
import pytest
import matplotlib

matplotlib.use("Agg")  # Use non-interactive backend for testing
import matplotlib.pyplot as plt
import tempfile
import os

from statmatch.nnd_hotdeck import nnd_hotdeck
from statmatch.propensity_matching import propensity_hotdeck
from statmatch.diagnostics import (
    match_diagnostics,
    MatchDiagnostics,
    standardized_mean_diff,
    variance_ratio,
    ks_test_balance,
    love_plot,
)


class TestStandardizedMeanDiff:
    """Test suite for standardized_mean_diff function."""

    def test_smd_identical_means(self):
        """Test SMD is zero when means are identical."""
        x1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        x2 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        smd = standardized_mean_diff(x1, x2)
        assert np.isclose(smd, 0.0, atol=1e-10)

    def test_smd_different_means(self):
        """Test SMD calculation with different means."""
        # Known values for verification
        x1 = np.array([0.0, 0.0, 0.0, 0.0])  # mean=0, std=0
        x2 = np.array([1.0, 1.0, 1.0, 1.0])  # mean=1, std=0
        # With zero variance, should handle gracefully (returns inf or nan)
        smd = standardized_mean_diff(x1, x2)
        # When means differ but variance is 0, result is -inf (negative because
        # mean1 < mean2)
        assert np.isinf(smd) or np.isnan(smd)

    def test_smd_known_calculation(self):
        """Test SMD with known calculation."""
        # Create arrays with known statistics
        np.random.seed(42)
        x1 = np.random.normal(0, 1, 1000)
        x2 = np.random.normal(0.5, 1, 1000)
        smd = standardized_mean_diff(x1, x2)
        # SMD should be approximately -0.5 (0 - 0.5) / pooled_std
        assert -0.7 < smd < -0.3

    def test_smd_symmetry(self):
        """Test SMD is antisymmetric when swapping arguments."""
        np.random.seed(42)
        x1 = np.random.normal(0, 1, 100)
        x2 = np.random.normal(1, 1.5, 100)
        smd1 = standardized_mean_diff(x1, x2)
        smd2 = standardized_mean_diff(x2, x1)
        assert np.isclose(smd1, -smd2, rtol=1e-10)


class TestVarianceRatio:
    """Test suite for variance_ratio function."""

    def test_variance_ratio_equal_variance(self):
        """Test variance ratio is 1 for equal variance."""
        np.random.seed(42)
        x1 = np.random.normal(0, 1, 100)
        x2 = np.random.normal(0, 1, 100)
        vr = variance_ratio(x1, x2)
        # Should be close to 1 (within sampling variation)
        assert 0.7 < vr < 1.5

    def test_variance_ratio_known_value(self):
        """Test variance ratio with known variance."""
        x1 = np.array([1, 2, 3, 4, 5])  # var = 2.5
        x2 = np.array([1, 3, 5, 7, 9])  # var = 10
        vr = variance_ratio(x1, x2)
        assert np.isclose(vr, 0.25, rtol=0.1)

    def test_variance_ratio_always_positive(self):
        """Test variance ratio is always positive."""
        np.random.seed(42)
        x1 = np.random.normal(0, 1, 50)
        x2 = np.random.normal(0, 2, 50)
        vr = variance_ratio(x1, x2)
        assert vr > 0


class TestKSTestBalance:
    """Test suite for ks_test_balance function."""

    def test_ks_identical_distributions(self):
        """Test KS test for identical distributions."""
        np.random.seed(42)
        x = np.random.normal(0, 1, 100)
        stat, pval = ks_test_balance(x, x)
        assert stat == 0.0
        assert pval == 1.0

    def test_ks_different_distributions(self):
        """Test KS test for different distributions."""
        np.random.seed(42)
        x1 = np.random.normal(0, 1, 100)
        x2 = np.random.normal(2, 1, 100)
        stat, pval = ks_test_balance(x1, x2)
        assert stat > 0
        assert pval < 0.05  # Should reject null hypothesis

    def test_ks_returns_tuple(self):
        """Test KS test returns tuple of (statistic, pvalue)."""
        np.random.seed(42)
        x1 = np.random.normal(0, 1, 50)
        x2 = np.random.normal(0, 1, 50)
        result = ks_test_balance(x1, x2)
        assert isinstance(result, tuple)
        assert len(result) == 2


class TestLovePlot:
    """Test suite for love_plot function."""

    def test_love_plot_returns_figure(self):
        """Test love_plot returns a matplotlib figure."""
        smd_before = {"var1": 0.3, "var2": -0.2, "var3": 0.5}
        smd_after = {"var1": 0.05, "var2": -0.03, "var3": 0.08}
        fig = love_plot(smd_before, smd_after)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_love_plot_shows_threshold(self):
        """Test love_plot includes threshold line at 0.1."""
        smd_before = {"x1": 0.4, "x2": 0.2}
        smd_after = {"x1": 0.08, "x2": 0.05}
        fig = love_plot(smd_before, smd_after, threshold=0.1)
        # Should have axes with lines
        ax = fig.axes[0]
        lines = [c for c in ax.get_children() if isinstance(c, plt.Line2D)]
        assert len(lines) > 0
        plt.close(fig)

    def test_love_plot_single_variable(self):
        """Test love_plot with single variable."""
        smd_before = {"income": 0.5}
        smd_after = {"income": 0.02}
        fig = love_plot(smd_before, smd_after)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestMatchDiagnostics:
    """Test suite for MatchDiagnostics class."""

    @pytest.fixture
    def sample_match_data(self):
        """Create sample matching data and perform matching."""
        np.random.seed(42)

        # Donor data
        n_don = 100
        data_don = pd.DataFrame(
            {
                "x1": np.random.normal(0, 1, n_don),
                "x2": np.random.normal(0, 2, n_don),
                "z": np.random.normal(50, 10, n_don),  # Variable to donate
            }
        )

        # Recipient data
        n_rec = 50
        data_rec = pd.DataFrame(
            {
                "x1": np.random.normal(0.2, 1, n_rec),
                "x2": np.random.normal(0.3, 2, n_rec),
            }
        )

        match_vars = ["x1", "x2"]

        # Perform matching
        result = nnd_hotdeck(
            data_rec=data_rec,
            data_don=data_don,
            match_vars=match_vars,
            dist_fun="euclidean",
        )

        return result, data_rec, data_don, match_vars

    def test_balance_table_returns_dataframe(self, sample_match_data):
        """Test balance_table returns a DataFrame."""
        result, data_rec, data_don, match_vars = sample_match_data
        diag = match_diagnostics(
            result=result,
            data_rec=data_rec,
            data_don=data_don,
            match_vars=match_vars,
        )
        balance = diag.balance_table()
        assert isinstance(balance, pd.DataFrame)
        assert "smd_before" in balance.columns or "SMD Before" in balance.columns

    def test_balance_table_has_all_match_vars(self, sample_match_data):
        """Test balance_table includes all matching variables."""
        result, data_rec, data_don, match_vars = sample_match_data
        diag = match_diagnostics(
            result=result,
            data_rec=data_rec,
            data_don=data_don,
            match_vars=match_vars,
        )
        balance = diag.balance_table()
        for var in match_vars:
            assert var in balance.index or var in balance["variable"].values

    def test_distance_distribution_returns_figure(self, sample_match_data):
        """Test distance_distribution returns a matplotlib figure."""
        result, data_rec, data_don, match_vars = sample_match_data
        diag = match_diagnostics(
            result=result,
            data_rec=data_rec,
            data_don=data_don,
            match_vars=match_vars,
        )
        fig = diag.distance_distribution()
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_donor_usage_returns_series_or_dict(self, sample_match_data):
        """Test donor_usage returns usage counts."""
        result, data_rec, data_don, match_vars = sample_match_data
        diag = match_diagnostics(
            result=result,
            data_rec=data_rec,
            data_don=data_don,
            match_vars=match_vars,
        )
        usage = diag.donor_usage()
        assert isinstance(usage, (pd.Series, dict, np.ndarray))

    def test_summary_returns_string(self, sample_match_data):
        """Test summary returns a string."""
        result, data_rec, data_don, match_vars = sample_match_data
        diag = match_diagnostics(
            result=result,
            data_rec=data_rec,
            data_don=data_don,
            match_vars=match_vars,
        )
        summary = diag.summary()
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_to_dict_returns_dict(self, sample_match_data):
        """Test to_dict returns a dictionary."""
        result, data_rec, data_don, match_vars = sample_match_data
        diag = match_diagnostics(
            result=result,
            data_rec=data_rec,
            data_don=data_don,
            match_vars=match_vars,
        )
        result_dict = diag.to_dict()
        assert isinstance(result_dict, dict)
        assert "balance" in result_dict or "smd" in result_dict

    def test_to_html_creates_file(self, sample_match_data):
        """Test to_html creates an HTML file."""
        result, data_rec, data_don, match_vars = sample_match_data
        diag = match_diagnostics(
            result=result,
            data_rec=data_rec,
            data_don=data_don,
            match_vars=match_vars,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = os.path.join(tmpdir, "diagnostics.html")
            diag.to_html(html_path)
            assert os.path.exists(html_path)
            # Verify it's valid HTML
            with open(html_path, "r") as f:
                content = f.read()
            assert "<html" in content.lower()

    def test_overlap_plot_returns_figure(self, sample_match_data):
        """Test overlap_plot returns a matplotlib figure."""
        result, data_rec, data_don, match_vars = sample_match_data
        diag = match_diagnostics(
            result=result,
            data_rec=data_rec,
            data_don=data_don,
            match_vars=match_vars,
        )
        fig = diag.overlap_plot()
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_cia_diagnostics_returns_dict(self, sample_match_data):
        """Test cia_diagnostics returns diagnostic info."""
        result, data_rec, data_don, match_vars = sample_match_data
        diag = match_diagnostics(
            result=result,
            data_rec=data_rec,
            data_don=data_don,
            match_vars=match_vars,
            z_vars=["z"],
        )
        cia = diag.cia_diagnostics()
        assert isinstance(cia, dict)


class TestMatchDiagnosticsFunction:
    """Test the match_diagnostics factory function."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        np.random.seed(42)

        n_don = 100
        data_don = pd.DataFrame(
            {
                "x1": np.random.normal(0, 1, n_don),
                "x2": np.random.normal(0, 2, n_don),
                "z": np.random.normal(50, 10, n_don),
            }
        )

        n_rec = 50
        data_rec = pd.DataFrame(
            {
                "x1": np.random.normal(0.2, 1, n_rec),
                "x2": np.random.normal(0.3, 2, n_rec),
            }
        )

        match_vars = ["x1", "x2"]

        result = nnd_hotdeck(
            data_rec=data_rec,
            data_don=data_don,
            match_vars=match_vars,
            dist_fun="euclidean",
        )

        return result, data_rec, data_don, match_vars

    def test_match_diagnostics_returns_object(self, sample_data):
        """Test match_diagnostics returns MatchDiagnostics object."""
        result, data_rec, data_don, match_vars = sample_data
        diag = match_diagnostics(
            result=result,
            data_rec=data_rec,
            data_don=data_don,
            match_vars=match_vars,
        )
        assert isinstance(diag, MatchDiagnostics)

    def test_diagnostics_with_z_vars(self, sample_data):
        """Test diagnostics with z_vars specified."""
        result, data_rec, data_don, match_vars = sample_data
        diag = match_diagnostics(
            result=result,
            data_rec=data_rec,
            data_don=data_don,
            match_vars=match_vars,
            z_vars=["z"],
        )
        assert isinstance(diag, MatchDiagnostics)


# summary() on version 0.2.0 for the match in test_all_matched_is_unchanged
SUMMARY_ALL_MATCHED = """\
============================================================
STATISTICAL MATCHING DIAGNOSTICS SUMMARY
============================================================

MATCHING INFO
----------------------------------------
Number of recipients: 4
Number of donors: 5
Matching variables: x
Donated variables: z

DISTANCE SUMMARY
----------------------------------------
Mean distance:   0.625000
Median distance: 0.500000
Std distance:    0.216506
Max distance:    1.000000

DONOR USAGE
----------------------------------------
Unique donors used: 3
Total donors:       5
Utilization rate:   60.0%
Max uses per donor: 2
Mean uses per donor: 1.33

BALANCE DIAGNOSTICS
----------------------------------------
Variable              SMD Before  SMD After  Status
x                     -0.3522     +0.1560     CAUTION

Note: |SMD| < 0.1 is considered good balance

============================================================"""


class TestUnmatchedRecipients:
    """Recipients that found no donor (position -1) are left out."""

    @pytest.fixture
    def data(self):
        """Recipients of which the last three are far from every donor."""
        rng = np.random.default_rng(0)
        x = np.r_[rng.normal(0, 1, 50), 8, 9, 10]
        data_rec = pd.DataFrame({"x": x, "x2": rng.normal(0, 1, 53)})
        data_don = pd.DataFrame(
            {
                "x": rng.normal(0, 1, 100),
                "x2": rng.normal(0, 1, 100),
                "z": rng.normal(50, 10, 100),
            }
        )
        return data_rec, data_don

    @pytest.mark.parametrize("match_vars", [["x"], ["x", "x2"]])
    def test_some_unmatched(self, data, match_vars, tmp_path):
        """Same diagnostics as if the unmatched recipients weren't in the data."""
        data_rec, data_don = data
        result = propensity_hotdeck(data_rec, data_don, match_vars, caliper=0.01)
        matched = result["noad.index"] >= 0
        n_unmatched = int((~matched).sum())
        assert 0 < n_unmatched < len(data_rec)

        diag = match_diagnostics(result, data_rec, data_don, match_vars, ["z"])
        only_matched = match_diagnostics(
            {
                "noad.index": result["noad.index"][matched],
                "dist.rd": result["dist.rd"][matched],
            },
            data_rec[matched],
            data_don,
            match_vars,
            ["z"],
        )

        pd.testing.assert_frame_equal(
            diag.balance_table(), only_matched.balance_table()
        )
        pd.testing.assert_series_equal(diag.donor_usage(), only_matched.donor_usage())
        assert diag.donor_usage().sum() == matched.sum()
        assert diag.n_unmatched == n_unmatched
        assert only_matched.n_unmatched == 0

        metrics, expected = diag.to_dict(), only_matched.to_dict()
        assert metrics.pop("n_unmatched") == n_unmatched
        assert metrics.pop("n_recipients") == len(data_rec)
        assert expected.pop("n_recipients") == matched.sum()
        assert metrics == expected
        assert np.isfinite(list(metrics["distances"].values())).all()

        assert f"Recipients with no donor: {n_unmatched}\n" in diag.summary()
        diag.to_html(str(tmp_path / "report.html"))
        html = (tmp_path / "report.html").read_text()
        assert f'{n_unmatched}</div>\n<div class="metric-label">Recipients with' in html

        for plot in ("overlap_plot", "distance_distribution"):
            figures = [getattr(d, plot)() for d in (diag, only_matched)]
            heights = [[p.get_height() for p in f.axes[0].patches] for f in figures]
            assert heights[0] == heights[1]
            plt.close("all")

    @pytest.mark.filterwarnings("error")
    @pytest.mark.parametrize("match_vars", [["x"], ["x", "x2"]])
    def test_all_unmatched(self, data, match_vars, tmp_path):
        """No donors used, and every statistic of the matches is NaN."""
        data_rec, data_don = data
        result = propensity_hotdeck(data_rec, data_don, match_vars, caliper=-1)
        assert (result["noad.index"] == -1).all()

        diag = match_diagnostics(result, data_rec, data_don, match_vars, ["z"])
        assert diag.donor_usage().empty
        assert diag.n_unmatched == len(data_rec)

        balance = diag.balance_table()
        assert balance["mean_don_after"].isna().all()
        assert balance["smd_after"].isna().all()

        metrics = diag.to_dict()
        assert metrics["n_unmatched"] == metrics["n_recipients"] == len(data_rec)
        assert np.isnan(list(metrics["distances"].values())).all()
        assert metrics["donor_usage"] == {
            "unique_donors": 0,
            "max_uses": 0,
            "mean_uses": 0.0,
            "utilization_rate": 0.0,
        }
        cia = metrics["cia_diagnostics"]
        assert np.isnan(list(cia["z_var_stats"]["z"].values())).all()
        assert np.isnan(cia["correlation_with_distance"]["z"]["correlation"])
        assert cia["match_quality_summary"]["unique_donors_used"] == 0

        assert f"Recipients with no donor: {len(data_rec)}\n" in diag.summary()
        diag.to_html(str(tmp_path / "report.html"))
        for fig in (
            diag.overlap_plot(),
            diag.overlap_plot("x"),
            diag.distance_distribution(),
        ):
            assert isinstance(fig, plt.Figure)
            plt.close(fig)

    def test_one_matched(self, data):
        """A correlation needs two matches; with one it is NaN, not an error."""
        data_rec, data_don = data
        positions = np.full(len(data_rec), -1)
        distances = np.full(len(data_rec), np.nan)
        positions[4], distances[4] = 7, 0.5
        result = {"noad.index": positions, "dist.rd": distances}
        diag = match_diagnostics(result, data_rec, data_don, ["x"], ["z"])
        cia = diag.cia_diagnostics()
        assert np.isnan(cia["correlation_with_distance"]["z"]["correlation"])
        assert cia["z_var_stats"]["z"]["mean"] == data_don["z"].iloc[7]
        assert cia["match_quality_summary"]["max_distance"] == 0.5

    def test_all_matched_is_unchanged(self, tmp_path):
        """With a donor for everyone, the output is what 0.2.0 gave."""
        data_rec = pd.DataFrame({"x": [1.0, 2.0, 4.0, 7.0]})
        data_don = pd.DataFrame(
            {"x": [1.5, 2.5, 6.0, 9.0, 3.5], "z": [10.0, 20.0, 40.0, 80.0, 30.0]}
        )
        result = {
            "noad.index": np.array([0, 0, 4, 2]),
            "dist.rd": np.array([0.5, 0.5, 0.5, 1.0]),
        }
        diag = match_diagnostics(result, data_rec, data_don, ["x"], ["z"])
        assert diag.summary() == SUMMARY_ALL_MATCHED

        metrics = diag.to_dict()
        assert list(metrics) == [
            "n_recipients",
            "n_donors",
            "match_vars",
            "z_vars",
            "balance",
            "smd_before",
            "smd_after",
            "distances",
            "donor_usage",
            "cia_diagnostics",
        ]
        assert metrics["distances"] == pytest.approx(
            {"mean": 0.625, "median": 0.5, "std": 0.046875**0.5, "min": 0.5, "max": 1}
        )
        assert metrics["cia_diagnostics"]["z_var_stats"]["z"] == pytest.approx(
            {"mean": 22.5, "std": 168.75**0.5, "min": 10, "max": 40}
        )
        assert diag.donor_usage().to_dict() == {0: 2, 2: 1, 4: 1}
        diag.to_html(str(tmp_path / "report.html"))
        assert "no donor" not in (tmp_path / "report.html").read_text()
