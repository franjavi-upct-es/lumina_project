# tests/test_run_lifelong_sim.py
"""Unit tests for the lifelong narrative summary (baseline, turnover, doubt).

These pin the *reporting* maths — pure functions, no DB or model needed — so the
story honestly contextualises the agent against buy-and-hold and surfaces its
turnover and uncertainty.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from scripts.run_lifelong_sim import _summarise


def _fake_run() -> dict:
    return {
        "equity_curve": [100.0, 110.0, 90.0, 150.0],  # final 150 (1.5x)
        "prices": np.array([10.0, 11.0, 12.0, 20.0]),  # buy-and-hold 2.0x
        "uncertainties": [0.1, 0.2, 0.3],
        "doubt_steps": 0,
        "total_cost": 4.0,
        "steps": 3,
        "n_trades": 3,
        "timestamps": np.array(
            ["2000-01-01", "2001-01-01"], dtype="datetime64[D]"
        ),
    }


def test_summary_reports_buy_and_hold_baseline() -> None:
    s = _summarise(
        _fake_run(),
        initial_capital=100.0,
        ticker="IBM",
        start=datetime(2000, 1, 1, tzinfo=UTC),
    )
    # Agent 1.5x vs buy-and-hold 2.0x -> lost to hold.
    assert s["total_multiple"] == 1.5
    assert s["buy_and_hold_multiple"] == 2.0
    assert s["buy_and_hold_final"] == 200.0
    assert s["beat_buy_and_hold"] is False
    assert s["beat_cash"] is True
    assert s["agent_vs_hold"] == 0.75


def test_summary_reports_turnover_and_cost() -> None:
    s = _summarise(
        _fake_run(),
        initial_capital=100.0,
        ticker="IBM",
        start=datetime(2000, 1, 1, tzinfo=UTC),
    )
    assert s["n_trades"] == 3
    assert s["pct_days_traded"] == 100.0  # 3 trades / 3 steps
    assert s["total_cost_paid"] == 4.0
    # cost as % of final equity (150) -> 4/150 ≈ 2.7%
    assert s["cost_pct_of_final_equity"] == 2.7


def test_summary_reports_uncertainty_distribution() -> None:
    s = _summarise(
        _fake_run(),
        initial_capital=100.0,
        ticker="IBM",
        start=datetime(2000, 1, 1, tzinfo=UTC),
    )
    u = s["uncertainty"]
    assert u["mean"] == 0.2
    assert u["max"] == 0.3
    assert s["doubt_steps"] == 0
