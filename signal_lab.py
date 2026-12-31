"""Signal Lab orchestrator, validation gates, and cross-sectional rankings.

Part of Epic 5 (issues #104, #136, #137, #138, #139):
- Implements institutional validation gates: |t_IC| >= 2.0, DSR > 0.50, net Sharpe > 0
- Tracks full signal catalog (price, event, ownership, options, short-interest)
- Filters ranks on /analytics: unvalidated signals NEVER contribute a rank
- Persists trial ledger for Deflated Sharpe Ratio
- Loud survivorship-bias caveat on all outputs

Evaluating the universe takes minutes of CPU on the demo host, so it never runs
in a web request: publish_snapshot() computes it (app.py's warmer runs this
file as a child process) and the page/API/analytics readers only load the
published snapshot.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import os
import pandas as pd

import db
import signal_dataset
import signal_metrics
import signal_trials
import signals_options_si
import signals_price
import percentiles
import snapshot_store

SURVIVORSHIP_CAVEAT = signal_dataset.SURVIVORSHIP_CAVEAT

SNAPSHOT_PROVIDER = "signal_lab"
PRICE_SIGNAL_KEYS = ("momentum_12_1", "low_volatility", "short_term_reversal", "residual_reversal")
# The cost assumptions offered by /signal-lab; only these are precomputed.
COST_CHOICES_BPS = (5.0, 10.0, 20.0)
DEFAULT_COST_BPS = 10.0
PENDING_REASON = "Not computed yet; a background job refreshes this daily"
LOAD_CHUNK = 50

VALIDATION_GATES: dict[str, dict] = {
    "min_abs_ic_t_stat": {
        "threshold": 2.0,
        "name": "Rank IC |t-stat|",
        "formula": "|mean_ic / se_HAC| >= 2.0",
        "description": "Spearman rank IC time-series mean must be statistically significant at 5% using Newey-West HAC errors.",
    },
    "min_cost_adjusted_sharpe": {
        "threshold": 0.0,
        "name": "Cost-Adjusted Sharpe",
        "formula": "Sharpe(spread_returns - turnover_costs) > 0.0",
        "description": "Decile 10 - Decile 1 spread must remain positive after turnover transaction costs.",
    },
    "min_deflated_sharpe": {
        "threshold": 0.50,
        "name": "Deflated Sharpe Ratio (DSR)",
        "formula": "DSR(trials) > 0.50",
        "description": "Probability that true Sharpe exceeds zero after penalizing for total multiple-testing trials.",
    },
    "min_observations": {
        "threshold": 63,
        "name": "Minimum Sample Span",
        "formula": "n_dates >= 63",
        "description": "At least one full calendar quarter of daily cross-sections required.",
    },
}

SIGNAL_CATALOG: dict[str, dict] = {
    "momentum_12_1": {
        "key": "momentum_12_1",
        "name": "12-1 Month Momentum",
        "category": "Price",
        "description": "Classic 12-month momentum skipping the most recent month (21 days) to avoid short-term reversal.",
        "type": "price",
    },
    "low_volatility": {
        "key": "low_volatility",
        "name": "Low-Volatility Anomaly",
        "category": "Price",
        "description": "Trailing 63-day realized volatility, negated. Institutional anomaly favoring low-beta / low-variance assets.",
        "type": "price",
    },
    "short_term_reversal": {
        "key": "short_term_reversal",
        "name": "Short-Term Reversal",
        "category": "Price",
        "description": "Trailing 21-day price return, negated. Mean-reversion candidate.",
        "type": "price",
    },
    "residual_reversal": {
        "key": "residual_reversal",
        "name": "Residual Reversal",
        "category": "Price",
        "description": "Trailing 21-day idiosyncratic return from factor model residuals, negated.",
        "type": "price",
    },
    "pead_drift": {
        "key": "pead_drift",
        "name": "Post-Earnings Announcement Drift (PEAD)",
        "category": "Event",
        "description": "Earnings surprise decile drift over subsequent 60 trading days.",
        "type": "event",
        "status": "insufficient_history",
        "caveat": "Descoped per ADR 0003: point-in-time multi-year surprise panel unavailable in free feeds.",
    },
    "insider_net_buying": {
        "key": "insider_net_buying",
        "name": "Insider Net Buying",
        "category": "Ownership",
        "description": "Net officer and director open-market purchases scaled by shares outstanding.",
        "type": "ownership",
        "status": "insufficient_history",
        "caveat": "Descoped per ADR 0003: multi-year SEC Form 4 bulk history unavailable.",
    },
    "vrp": {
        "key": "vrp",
        "name": "Variance Risk Premium (VRP)",
        "category": "Options",
        "description": "30-day implied volatility minus 30-day realized volatility.",
        "type": "options",
        "status": "accumulating",
        "caveat": "Accumulating daily history (< 63 trading days recorded).",
    },
    "iv_skew": {
        "key": "iv_skew",
        "name": "25-Delta IV Skew",
        "category": "Options",
        "description": "25-delta OTM put IV minus 25-delta OTM call IV.",
        "type": "options",
        "status": "accumulating",
        "caveat": "Accumulating daily history (< 63 trading days recorded).",
    },
    "short_interest_ratio": {
        "key": "short_interest_ratio",
        "name": "Short Interest / Days to Cover",
        "category": "Short Interest",
        "description": "Reported short interest relative to 30-day average daily volume.",
        "type": "short_interest",
        "status": "accumulating",
        "caveat": "Accumulating daily history (< 63 trading days recorded).",
    },
}


def _cached_universe_prices() -> dict[str, pd.DataFrame]:
    """Load cached close/volume for the S&P 500; {} when no constituent list is cached.

    Limits: reads LOAD_CHUNK symbols at a time. One query for every row roughly
    doubled the job's peak memory, which the demo host cannot spare.
    """
    constituents = db.cache_get("sp500", "constituents", ttl_hours=24)
    if not constituents:
        # Fall back to stale constituents if available (offline/graceful degradation)
        with db.get_conn() as conn:
            row = conn.execute(
                "SELECT payload FROM api_cache WHERE provider = 'sp500' AND key = 'constituents'"
            ).fetchone()
            if row:
                try:
                    import json
                    constituents = json.loads(row["payload"])
                except Exception:
                    constituents = []
    constituents = constituents or []
    symbols = {str(row.get("symbol", "")).strip().upper()
               for row in constituents if isinstance(row, dict)}
    symbols.discard("")

    ordered = sorted(symbols)
    prices: dict[str, pd.DataFrame] = {}
    for start in range(0, len(ordered), LOAD_CHUNK):
        batch = db.get_prices_batch(ordered[start:start + LOAD_CHUNK])
        prices.update({symbol: df[["close", "volume"]] for symbol, df in batch.items()})
    return prices


def evaluate_signal_gates(metrics: dict) -> tuple[bool, str, list[str]]:
    """Evaluate whether computed signal metrics pass all institutional gates."""
    reasons = []

    n_obs = metrics.get("n_dates", 0)
    min_obs = VALIDATION_GATES["min_observations"]["threshold"]
    if n_obs < min_obs:
        return False, "insufficient_history", [f"Sample span {n_obs} < {min_obs} minimum days"]

    t_stat = metrics.get("t_stat", 0.0)
    min_t = VALIDATION_GATES["min_abs_ic_t_stat"]["threshold"]
    if abs(t_stat) < min_t:
        reasons.append(f"Rank IC |t-stat| {abs(t_stat):.2f} < {min_t:.1f}")

    cost_sharpe = metrics.get("cost_adjusted_sharpe", 0.0)
    min_sharpe = VALIDATION_GATES["min_cost_adjusted_sharpe"]["threshold"]
    if cost_sharpe <= min_sharpe:
        reasons.append(f"Cost-adjusted Sharpe {cost_sharpe:.2f} <= {min_sharpe:.1f}")

    dsr = metrics.get("deflated_sharpe", 0.0)
    min_dsr = VALIDATION_GATES["min_deflated_sharpe"]["threshold"]
    if dsr <= min_dsr:
        reasons.append(f"Deflated Sharpe {dsr:.2f} <= {min_dsr:.2f}")

    if not reasons:
        return True, "validated", ["All institutional validation gates passed"]

    return False, "failed_validation", reasons


def _evaluate_price_signals(panel: pd.DataFrame) -> dict[float, list[dict]]:
    """Evaluate the price signals on a panel, once per offered cost assumption.

    Contract:
    - Returns {cost_bps: [row per PRICE_SIGNAL_KEYS]}.
    - Appends one trial per signal to the ledger (the default-cost evaluation).

    Limits: CPU-bound for minutes on the full universe; never call per request.
    """
    n_trials = signal_trials.get_total_trial_count()
    results: dict[float, list[dict]] = {cost: [] for cost in COST_CHOICES_BPS}

    for key in PRICE_SIGNAL_KEYS:
        # 1. IC and decile sorts are cost-independent, so compute them once
        ic_res = signal_metrics.compute_rank_ic(panel, signal_col=key, return_col="forward_ret_1d")
        decay = signal_metrics.compute_ic_decay(panel, signal_col=key, horizons=(5, 21))
        dec_res = signal_metrics.compute_decile_spreads(panel, signal_col=key, n_deciles=10)

        # 2. Only turnover costs, and therefore the gates, vary with cost_bps
        for cost_bps in COST_CHOICES_BPS:
            cost_res = signal_metrics.compute_turnover_and_costs(
                dec_res["weights_history"], dec_res["spread_series"], cost_bps=cost_bps, n_trials=n_trials
            )
            is_val, status_lbl, reasons = evaluate_signal_gates({
                "n_dates": ic_res["n_dates"],
                "t_stat": ic_res["t_stat"],
                "cost_adjusted_sharpe": cost_res["cost_adjusted_sharpe"],
                "deflated_sharpe": cost_res["deflated_sharpe"],
            })
            results[cost_bps].append({
                **_unscored_row(key, status_lbl, reasons),
                "mean_ic_1d": ic_res["mean_ic"],
                "mean_ic_5d": decay[5]["mean_ic"],
                "mean_ic_21d": decay[21]["mean_ic"],
                "t_stat": ic_res["t_stat"],
                "p_value": ic_res["p_value"],
                "decile_spread_ann": dec_res["spread_annualised_return"],
                "gross_sharpe": dec_res["gross_sharpe"],
                "turnover": cost_res["mean_turnover"],
                "cost_adjusted_sharpe": cost_res["cost_adjusted_sharpe"],
                "deflated_sharpe": cost_res["deflated_sharpe"],
                "n_dates": ic_res["n_dates"],
                "validated": is_val,
            })

            if cost_bps == DEFAULT_COST_BPS:
                signal_trials.record_signal_trial(
                    signal_name=key,
                    variant=f"cost_{cost_bps}bps",
                    metadata={"mean_ic": ic_res["mean_ic"], "t_stat": ic_res["t_stat"], "status": status_lbl},
                )

    return results


def _latest_ranks(panel: pd.DataFrame, key: str) -> dict[str, dict]:
    """Rank every ticker in the cross-section of its latest date for `key`.

    Returns {ticker: {value, rank, percentile}}; illiquid tickers and dates with
    fewer than 2 liquid peers are left out.
    """
    observed = panel[panel[key].notna()]
    latest = observed.index.to_series().groupby(observed["ticker"].to_numpy()).max()

    ranks: dict[str, dict] = {}
    # Most tickers share one latest date, so build each cross-section once
    for as_of, tickers in latest.groupby(latest):
        day = observed.loc[[as_of]]
        values = day[day["is_liquid"]].set_index("ticker")[key]
        if len(values) < 2:
            continue
        positions = values.rank(method="min", ascending=False)
        peers = values.tolist()
        for ticker in tickers.index.intersection(values.index):
            value = float(values[ticker])
            ranks[ticker] = {
                "value": value,
                "rank": int(positions[ticker]),
                "percentile": round(percentiles.percentile_rank(peers, value, min_peers=2), 1),
            }
    return ranks


def publish_snapshot(prices_map: dict[str, pd.DataFrame] | None = None) -> bool:
    """Evaluate the universe and publish the snapshot every reader serves.

    Contract:
    - Returns True after publishing.
    - Returns False, leaving the last snapshot in place, when fewer than 5
      tickers have enough history (e.g. a fresh database).

    Limits: minutes of CPU and several hundred MB on the full universe.
    """
    if prices_map is None:
        prices_map = _cached_universe_prices()
    spy_df = prices_map.get("SPY")
    if spy_df is None:
        spy_df = db.get_prices("SPY")

    # 1. Too small a universe -> publish nothing rather than a day of zeros
    panel = signal_dataset.build_research_panel(prices_map, min_history=63)["panel"]
    del prices_map  # the panel holds everything; free the per-ticker frames
    if panel.empty or panel["ticker"].nunique() < 5:
        return False

    # 2. One panel feeds both the gates and the ranks
    panel = signals_price.add_price_signals_to_panel(panel, spy_df=spy_df)
    by_cost = _evaluate_price_signals(panel)

    # 3. Ranks exist only for signals validated at the default cost
    ranks = {row["key"]: _latest_ranks(panel, row["key"])
             for row in by_cost[DEFAULT_COST_BPS] if row["validated"]}

    snapshot_store.publish(SNAPSHOT_PROVIDER, snapshot_store.new_snapshot_id(), {
        "computed_at": datetime.utcnow().isoformat(),
        "price_signals": {f"{cost:g}": rows for cost, rows in by_cost.items()},
        "total_trials": signal_trials.get_total_trial_count(),
        "ranks": ranks,
    })
    return True


def snapshot_is_fresh(max_age_hours: float = 20.0) -> bool:
    """True when the published snapshot is younger than max_age_hours."""
    snapshot = snapshot_store.current(SNAPSHOT_PROVIDER)
    if not snapshot:
        return False
    age = datetime.utcnow() - datetime.fromisoformat(snapshot["computed_at"])
    return age < timedelta(hours=max_age_hours)


def _unscored_row(key: str, status: str, reasons: list[str]) -> dict:
    """Table row for a signal with no metrics: unvalidated, every number None."""
    defn = SIGNAL_CATALOG[key]
    return {
        "key": key,
        "name": defn["name"],
        "category": defn["category"],
        "description": defn["description"],
        "mean_ic_1d": None,
        "mean_ic_5d": None,
        "mean_ic_21d": None,
        "t_stat": None,
        "decile_spread_ann": None,
        "gross_sharpe": None,
        "turnover": None,
        "cost_adjusted_sharpe": None,
        "deflated_sharpe": None,
        "n_dates": 0,
        "validated": False,
        "status": status,
        "validation_reasons": reasons,
    }


def _signal_rows(snapshot: dict | None, cost_bps: float) -> list[dict]:
    """All catalog rows in display order; price rows are "pending" without a snapshot."""
    if snapshot:
        rows = list(snapshot["price_signals"][f"{cost_bps:g}"])
    else:
        rows = [_unscored_row(key, "pending", [PENDING_REASON]) for key in PRICE_SIGNAL_KEYS]

    # Options/short-interest, then event/ownership: status comes from the catalog
    for key in ("vrp", "iv_skew", "short_interest_ratio", "pead_drift", "insider_net_buying"):
        defn = SIGNAL_CATALOG[key]
        rows.append(_unscored_row(key, defn["status"], [defn["caveat"]]))
    return rows


def build_signal_lab_payload(cost_bps: float = DEFAULT_COST_BPS) -> dict:
    """Build the /signal-lab page and API payload from the published snapshot.

    Contract:
    - A cost_bps outside COST_CHOICES_BPS is replaced by the default, and the
      returned cost_bps says which one was used.
    - Before the first publish, price rows are "pending" and as_of is None.

    Limits: read-only; never computes, so it is safe in a request.
    """
    if cost_bps not in COST_CHOICES_BPS:
        cost_bps = DEFAULT_COST_BPS
    snapshot = snapshot_store.current(SNAPSHOT_PROVIDER)

    return {
        "signals": _signal_rows(snapshot, cost_bps),
        "validation_gates": VALIDATION_GATES,
        "cost_bps": cost_bps,
        "total_trials": snapshot["total_trials"] if snapshot else signal_trials.get_total_trial_count(),
        "survivorship_caveat": SURVIVORSHIP_CAVEAT,
        "as_of": snapshot["computed_at"][:10] if snapshot else None,
    }


def get_ticker_signal_ranks(ticker: str) -> list[dict]:
    """Retrieve cross-sectional ranks for a ticker, strictly enforcing validation gates.

    RULE: Unvalidated signals never contribute a rank to /analytics.
    They are returned with rank=None, percentile=None, and status="unvalidated".

    Read-only: serves the published snapshot. A ticker outside the research
    universe has no rank.
    """
    ticker = ticker.upper()
    # One snapshot read, so statuses and ranks come from the same publish
    snapshot = snapshot_store.current(SNAPSHOT_PROVIDER)
    signals_eval = {row["key"]: row for row in _signal_rows(snapshot, DEFAULT_COST_BPS)}
    published_ranks = (snapshot or {}).get("ranks", {})

    ticker_ranks = []
    for key, defn in SIGNAL_CATALOG.items():
        row = signals_eval[key]
        entry = {
            "key": key,
            "name": defn["name"],
            "category": defn["category"],
            "description": defn["description"],
            "validated": row["validated"],
            "status": row["status"],
            "rank": None,
            "percentile": None,
            "value": None,
            "reasons": row["validation_reasons"],
        }
        # Keep ranks behind the same validation gate as the displayed status
        if row["validated"]:
            entry.update(published_ranks.get(key, {}).get(ticker, {}))
        ticker_ranks.append(entry)

    return ticker_ranks


if __name__ == "__main__":
    # Lowest priority: web requests on the same small host come first
    os.nice(19)
    print(f"[signal_lab] published={publish_snapshot()}", flush=True)
