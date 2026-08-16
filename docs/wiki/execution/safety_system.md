# Safety System: Arbitrator, Rules, and Kill Switch

??? note "Relevant source files"

    - [gh:backend/execution/safety/rules.py]
    - [gh:backend/execution/safety/arbitrator.py]
    - [gh:backend/execution/safety/kill_switch.py]
    - [gh:backend/execution/safety/risk_monitor.py]
    - [gh:backend/execution/orchestrator.py]
    - [gh:backend/api/routes/risk.py]

The safety system is independent of the learned policy. It can override an
agent decision, reduce or close exposure, liquidate every broker position, and
expose vetoes and state transitions through Prometheus metrics.

## Arbitration contract

`ExecutionOrchestrator` creates one `SafetyContext` for every execution
attempt. The context contains:

- the raw 4-D action;
- current position as an equity fraction;
- current and peak equity;
- model uncertainty;
- canonical kill-switch state;
- consecutive losses and rule thresholds.

`SafetyArbitrator.evaluate()` runs every configured rule. Approval requires all
rules to return `allow=True`; evaluation does not stop after the first veto, so
the decision records every rule that fired.

When a veto occurs, the default `force_close_on_veto=True` behavior targets
zero exposure if a position is open and holds if already flat. Setting it to
`False` preserves the current position. The orchestrator then submits a closing
order only when the safe target differs from current exposure.

## Default rules

Rules are pure callables in `backend.execution.safety.rules`. Their order does
not change the unanimous decision.

| Rule | Veto condition |
| --- | --- |
| `rule_kill_switch` | `LIQUIDATE_ALL`, or a `CLOSE_ONLY` action whose direction magnitude exceeds current exposure. |
| `rule_max_drawdown` | Drawdown from `peak_equity` is greater than `max_drawdown_pct` (default 20%). |
| `rule_uncertainty` | Uncertainty is above the threshold (default 0.85). |
| `rule_position_limit` | Decoded target magnitude exceeds `max_position` (default 1.0). |
| `rule_size_cap` | Decoded size factor exceeds `max_size_per_trade` (default 0.5). |
| `rule_no_flip_high_uncertainty` | A long/short sign flip is requested while uncertainty is above 0.7. |
| `rule_loss_streak` | Five or more consecutive losing account observations are recorded. |

The live loop supplies peak equity and loss streak. If a different caller omits
them, the orchestrator uses current equity as the peak and zero losses.

## Kill-switch states

`KillSwitch` stores the canonical state at Redis key `safety:kill_switch`.

- `NORMAL` allows the remaining rules to decide.
- `CLOSE_ONLY` blocks exposure-increasing actions through the rule set.
- `LIQUIDATE_ALL` takes an orchestrator fast path that calls
  `broker.liquidate_all()`.

`KillSwitch.set_state()` writes Redis and publishes the new value on
`safety:kill_switch:events`. `escalate()` moves one level at a time from
`NORMAL` to `CLOSE_ONLY` to `LIQUIDATE_ALL`.

If the key is absent or contains an unknown value, `get_state()` currently
returns `NORMAL`. A Redis access failure is not swallowed. Operators should
therefore monitor Redis availability and consider changing absent/corrupt-state
handling to fail closed before unattended live deployment.

## Process-local liquidation latch

`LocalKillSwitchListener` synchronizes from Redis at startup and subscribes to
state-change events. It arms the singleton `LocalKillSwitch` only for
`LIQUIDATE_ALL`; `NORMAL` and `CLOSE_ONLY` disarm it. Live decision loops check
the latch before state fetch, model inference, or order submission.

The latch removes Redis from that hot-path check, while the orchestrator still
reads Redis before every execution. Pub/sub delivery has no hard latency SLA;
the repository's benchmark can measure it in a target deployment. A listener
reconnects with capped backoff after transient subscription errors.

## Autonomous drawdown escalation

`RiskMonitor` polls `broker.get_account()` on a configurable interval (five
seconds by default), tracks peak equity in process, and applies two thresholds:

- soft breach: move `NORMAL` to `CLOSE_ONLY`;
- hard breach: move any non-liquidating state to `LIQUIDATE_ALL`.

Peak equity resets when the process restarts. Persisting it durably is required
before treating the monitor as a complete production risk ledger.

## Operator API

`GET /api/risk/kill-switch` reads the state. `POST
/api/risk/kill-switch` accepts a state and reason, persists the state, and
publishes the transition. Both routes use the API-key dependency.

Example request:

```bash
curl -X POST http://localhost:8000/api/risk/kill-switch \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: <configured-key>' \
  -d '{"state":"LIQUIDATE_ALL","reason":"operator drill"}'
```

Resetting to `NORMAL` is a separate explicit request. The API currently returns
response time as `set_at`; it does not store transition history.

## Metrics and verification

The implementation exposes counters for approvals, per-rule vetoes, submitted
and rejected orders, kill-switch trips, local-latch hits, and a numeric
kill-switch gauge. Run the safety-focused tests before deployment:

```bash
uv run pytest -q tests/execution
uv run python scripts/benchmark_e2e.py
```

Before any unattended paper or live trial, also verify broker credentials,
price freshness, Redis monitoring, process supervision, restart behavior,
liquidation idempotency, and an operator-authenticated kill-switch drill.
