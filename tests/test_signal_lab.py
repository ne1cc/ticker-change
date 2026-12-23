"""Tests for Signal Lab, validation gates, and /analytics integration (issue #139)."""
import os
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

import app as app_module
import db
import signal_lab
import signals


class TestSignalLab(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_signal_lab.db")
        self.patch_db = patch.object(db, "DB_PATH", self.db_path)
        self.patch_db.start()
        db.init_db()

        self.client = app_module.app.test_client()

    def tearDown(self):
        self.patch_db.stop()
        self.tmp_dir.cleanup()

    def test_validation_gates_configured_and_displayed(self):
        """Validation gates are explicitly defined with required institutional thresholds."""
        gates = signal_lab.VALIDATION_GATES
        self.assertIn("min_abs_ic_t_stat", gates)
        self.assertIn("min_cost_adjusted_sharpe", gates)
        self.assertIn("min_deflated_sharpe", gates)
        self.assertIn("min_observations", gates)

        self.assertEqual(gates["min_abs_ic_t_stat"]["threshold"], 2.0)
        self.assertEqual(gates["min_cost_adjusted_sharpe"]["threshold"], 0.0)
        self.assertEqual(gates["min_deflated_sharpe"]["threshold"], 0.50)
        self.assertEqual(gates["min_observations"]["threshold"], 63)

    def test_unvalidated_signals_never_contribute_rank_to_analytics(self):
        """Unvalidated signals must NEVER contribute a rank or percentile to /analytics."""
        ranks = signal_lab.get_ticker_signal_ranks("AAPL")
        for s in ranks:
            if not s["validated"]:
                self.assertIsNone(
                    s["rank"],
                    f"Unvalidated signal '{s['name']}' illegally contributed a numeric rank!",
                )
                self.assertIsNone(
                    s["percentile"],
                    f"Unvalidated signal '{s['name']}' illegally contributed a numeric percentile!",
                )

    def _prices(self):
        """Ten tickers over 80 days; T9 fell furthest, so it tops short-term reversal."""
        dates = pd.date_range("2024-01-01", periods=80, freq="B")
        return {
            f"T{i}": pd.DataFrame({
                "close": 50 + i + np.arange(len(dates)) * (0.02 - i * 0.001),
                "volume": np.full(len(dates), 100_000.0),
            }, index=dates)
            for i in range(10)
        }

    def test_validated_signal_returns_ticker_rank_and_percentile(self):
        """Published ranks use the ticker's latest cross-section, at every cost."""
        passing = (True, "validated", [])
        with patch.object(signal_lab, "evaluate_signal_gates", return_value=passing):
            self.assertTrue(signal_lab.publish_snapshot(prices_map=self._prices()))

        ranks = signal_lab.get_ticker_signal_ranks("t9")
        reversal = next(s for s in ranks if s["key"] == "short_term_reversal")
        self.assertEqual(reversal["rank"], 1)
        self.assertIsNotNone(reversal["value"])
        self.assertEqual(reversal["percentile"], 95.0)

        # A ticker outside the universe is validated but unranked
        outside = next(s for s in signal_lab.get_ticker_signal_ranks("ZZZ")
                       if s["key"] == "short_term_reversal")
        self.assertIsNone(outside["rank"])

        for cost in signal_lab.COST_CHOICES_BPS:
            self.assertEqual(signal_lab.build_signal_lab_payload(cost)["cost_bps"], cost)
        self.assertEqual(signal_lab.build_signal_lab_payload(7.0)["cost_bps"], 10.0)

    def test_requests_read_the_snapshot_and_never_compute(self):
        """Every request path must stay read-only: computing there hung the demo."""
        compute = AssertionError("computed inside a request")
        with patch.object(signal_lab, "publish_snapshot", side_effect=compute), \
                patch.object(db, "get_prices_batch", side_effect=compute):
            self.assertEqual(self.client.get("/signal-lab").status_code, 200)
            data = self.client.get("/api/signal-lab").get_json()
            signal_lab.get_ticker_signal_ranks("AAPL")

        self.assertEqual(data["signals"][0]["status"], "pending")
        self.assertIsNone(data["as_of"])
        self.assertEqual(data["total_trials"], 1)

    def test_snapshot_uses_cached_constituents_and_needs_a_universe(self):
        db.cache_set("sp500", "constituents", [
            {"symbol": "MSFT"}, {"symbol": "NVDA"},
        ])
        with patch.object(db, "get_prices_batch", return_value={}) as get_prices_batch:
            self.assertFalse(signal_lab.publish_snapshot())

        get_prices_batch.assert_called_once_with(["MSFT", "NVDA"])
        self.assertFalse(signal_lab.snapshot_is_fresh())

    def test_hand_weighted_composite_removed_or_replaced_by_data_driven_weights(self):
        """Hand-weighted composite is removed and replaced by data-driven weights."""
        # signals.WEIGHTS should match signals.DATA_DRIVEN_WEIGHTS
        self.assertEqual(signals.WEIGHTS, signals.DATA_DRIVEN_WEIGHTS)
        # Verify no subjective tilt like trend=0.20 vs tail_risk=0.05
        weights_values = set(signals.WEIGHTS.values())
        self.assertEqual(len(weights_values), 1, "Subjective asymmetric weights still present!")

    def test_signal_lab_route_renders_table_and_gates(self):
        """The /signal-lab route serves HTTP 200 and renders the matrix and survivorship caveat."""
        res = self.client.get("/signal-lab")
        self.assertEqual(res.status_code, 200)
        html = res.data.decode("utf-8")

        self.assertIn("Signal Lab", html)
        self.assertIn("Survivorship Bias Disclosure", html)
        self.assertIn(signal_lab.SURVIVORSHIP_CAVEAT, html)
        self.assertIn("Rank IC |t-stat|", html)
        self.assertIn("Deflated Sharpe Ratio (DSR)", html)
        self.assertIn("12-1 Month Momentum", html)
        self.assertIn("Short-Term Reversal", html)
        self.assertIn("Post-Earnings Announcement Drift", html)
        self.assertIn("Variance Risk Premium", html)

    def test_signal_lab_api_returns_structured_json(self):
        """The /api/signal-lab endpoint returns complete JSON metadata."""
        res = self.client.get("/api/signal-lab?cost_bps=10")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()

        self.assertIn("signals", data)
        self.assertIn("validation_gates", data)
        self.assertIn("survivorship_caveat", data)
        self.assertIn("total_trials", data)
        self.assertEqual(data["cost_bps"], 10.0)

        signals_by_key = {s["key"]: s for s in data["signals"]}
        self.assertIn("momentum_12_1", signals_by_key)
        self.assertIn("low_volatility", signals_by_key)
        self.assertIn("vrp", signals_by_key)
        self.assertIn("pead_drift", signals_by_key)

        # PEAD must have descoped status per ADR 0003
        self.assertEqual(signals_by_key["pead_drift"]["status"], "insufficient_history")
        # VRP must have accumulating status per issue 138
        self.assertEqual(signals_by_key["vrp"]["status"], "accumulating")


if __name__ == "__main__":
    unittest.main()
