# Autonomous trader: uncertainty, evolution, and safety

## Decision

Lumina should use a **frozen champion plus isolated challenger**, not a policy
that updates itself inside the live order loop.

The champion is the only model eligible to serve decisions. New observations
and their delayed outcomes are written to a replay ledger. A challenger can
learn from outcomes only after they mature, then it must beat the champion on
unseen historical and synthetic scenarios. Passing the automated gates creates
a promotion recommendation; it does not replace the served checkpoint. A human
must approve a versioned promotion and the previous champion remains the
immediate rollback target.

There is no bulletproof market model. Markets are non-stationary, data can be
wrong, brokers can behave differently from simulations, and losses cannot be
eliminated. The practical target is a system that is bounded, observable,
reproducible, fail-closed, and able to stop safely.

~~~mermaid
flowchart LR
    A[Timestamped market data] --> B[Quality and freshness gate]
    B --> C[Frozen champion]
    C --> D[Independent deterministic risk layer]
    D --> E[Idempotent execution]
    A --> F[Immutable replay ledger]
    E --> F
    F --> G[Delayed outcomes mature]
    G --> H[Isolated challenger]
    H --> I[Unseen scenario battery]
    I --> J{All gates pass?}
    J -- No --> K[Reject and retain champion]
    J -- Yes --> L[Promotion recommendation]
    L --> M[Human approval and canary]
    M --> C
~~~

## What is implemented

The implementation is under backend/simulation/sandbox/ and is driven by
scripts/run_trading_sandboxes.py.

| Component | Safety property |
| --- | --- |
| Causal scenario factory | State at time *t* uses only information available at or before *t*. |
| Scenario battery | Calm, regime shift, flash crash, liquidity drought, feature drift, and stale observations. |
| Frozen champion | Challenger training operates on deep copies and cannot mutate the supplied champion. |
| Delayed targets | A target is admitted only after its configured price horizon has elapsed. |
| Anchored challenger | Small updates combine matured-target likelihood, behavior distillation, parameter anchoring, and gradient clipping. |
| Separate evaluation stream | Evaluation scenarios use independent random streams and are not the path used for adaptation. |
| Advisory promotion gates | Reject non-finite metrics, drawdown termination, scenario regression, and excessive parameter or action drift. |
| Evolution telemetry | Each generation records data processed, labels matured, update loss, equity, drawdown, uncertainty, veto rates, drift, and a model fingerprint. |
| Shadow live | Reads fresh Redis states and ticks, compares champion/challenger, matures one-tick outcomes, and contains no broker integration. |
| Provenance-safe real replay | Production training/replay callers disable silent synthetic fallback when real encoders or real windows are unavailable. |
| Corrected uncertainty path | Dropout variability is measured on distribution modes, excluding random exploration draws. The executable PPO action carries its own log probability. |

The challenger is saved below the selected artifact directory. The sandbox
never overwrites models/agent/final.pt.

## Sandbox ladder

Run these stages in order. Evidence from one stage cannot replace a later
stage.

### 0. Deterministic and property tests

Required checks include:

- no lookahead in features, labels, splits, or execution prices;
- finite outputs for NaN, infinity, missing, duplicated, and out-of-order data;
- deterministic replay from an input ledger and seed;
- order idempotency, reconciliation, retry limits, and rate limits;
- risk invariants that cannot be bypassed by the learned policy.

### 1. Causal synthetic evolution

This stage verifies adaptation and safety mechanics, not profitability.

~~~bash
uv run python scripts/run_trading_sandboxes.py evolve \
  --checkpoint models/agent/final.pt \
  --training-scenario regime_shift \
  --steps 256 \
  --output-dir artifacts/sandboxes/regime_shift
~~~

Use --allow-random only for a wiring smoke test. A random checkpoint is not
promotion evidence.

Repeat with the other scenarios. The standard evaluation battery always uses
independent scenario paths:

- **calm**: stationary control;
- **regime shift**: trend, volatile bear phase, recovery;
- **flash crash**: gap, aftershocks, incomplete recovery;
- **liquidity drought**: 35 bps slippage, higher commission, collapsing volume;
- **feature drift**: changed latent mapping with raised data uncertainty;
- **stale data**: five-bar observation delay through a regime transition.

### 2. Historical walk-forward replay

Use the existing historical generator, lifelong replay, and Arena, but require:

- point-in-time universes including delisted names;
- corporate actions, borrow availability, funding, fees, and session calendars;
- purge and embargo around every train/evaluation boundary;
- versioned encoder and feature definitions;
- allow_synthetic_fallback=False;
- per-timestep causal encodings;
- a versioned behavioral-cloning dataset with a real price/action oracle.

The current fallback expert that interprets an arbitrary latent component as a
price signal is not acceptable promotion evidence. A missing real dataset or
encoder must fail the run.

### 3. Shadow live with real market data and no orders

“Real-live” initially means live input, not live money:

~~~bash
uv run python scripts/run_trading_sandboxes.py shadow-live \
  --checkpoint models/agent/final.pt \
  --challenger artifacts/sandboxes/regime_shift/challenger.pt \
  --tickers SPY QQQ \
  --records 1000 \
  --output artifacts/sandboxes/shadow.jsonl
~~~

The recorder rejects absent, malformed, non-finite, future-dated, and stale
inputs. Every output row says orders_submitted: 0 and records model action drift
and the next observed price outcome.

Run shadow mode for multiple complete market regimes and operational events,
not merely for a fixed number of hours.

### 4. Broker paper and fault injection

Paper trading is a system integration test. It is not a faithful market
simulator. Inject:

- delayed acknowledgements, rejected orders, partial fills, and no fills;
- spread expansion, price gaps, halts, disconnects, and rate limiting;
- duplicate requests and process restarts between submit and acknowledgement;
- stale Redis, missing perception models, clock skew, and telemetry failure;
- short-sale rejection, borrow loss, margin change, and fee changes.

Reconcile broker positions, cash, open orders, and fills against the internal
ledger after every restart.

### 5. Manual canary

This stage is deliberately not automated by the sandbox. It requires legal and
broker approval, explicit human authorization, an independent kill switch, and
a tiny hard notional cap. Increase exposure only after a predeclared review
window. Any unexplained mismatch returns the system to shadow mode.

## Promotion contract

A candidate must satisfy every condition:

1. Inputs, code commit, configuration, seeds, datasets, encoder versions, and
   checkpoint hashes are recorded.
2. Training labels were unavailable at decision time and matured before use.
3. Evaluation paths were not used for training, tuning, threshold selection,
   or early stopping.
4. All metrics are finite and no required scenario terminated on drawdown.
5. Drawdown stays within the absolute limit.
6. No scenario return regresses beyond its limit relative to the champion.
7. Median return, parameter drift, and action drift pass their declared gates.
8. Off-policy evaluation and confidence bounds support improvement over the
   champion; a point estimate is insufficient.
9. Shadow and paper ledgers reconcile exactly.
10. A human approves the immutable candidate fingerprint.

Promotion should use a signed manifest and an atomic pointer swap. Never write
over a checkpoint in place. Rollback swaps the pointer to the prior signed
champion and disables challenger learning until the incident is understood.

## Required model evolution views

evolution.jsonl is the source for the following plots:

- equity and drawdown against processed event time;
- epistemic uncertainty and both veto rates;
- matured-label and replay-buffer growth;
- update loss by generation;
- relative parameter drift and challenger fingerprint;
- champion/challenger return, drawdown, and Sharpe by scenario;
- action drift by asset, session, and detected regime in shadow mode.

Alerts should be based on distributions and rolling calibration, not a single
global uncertainty threshold. Calibration should be stratified by asset,
liquidity, session, regime, and data-source health.

## Remaining live-capital blockers

These are release blockers, even if the sandbox promotion result is eligible:

- PaperTradingRunner is still a heartbeat scaffold rather than a complete
  production composition root.
- Synchronous broker SDK calls are made from async methods and need bounded
  thread offloading, timeouts, and retry/idempotency rules.
- Live execution needs an exchange calendar/session gate, tick freshness at
  the decision boundary, minimum notional, rate limits, durable client order
  IDs, and open-order reconciliation.
- Each asset needs isolated agent/gate state; a shared rolling uncertainty
  history contaminates thresholds across tickers.
- Risk and telemetry failures must stop or reduce trading, not be logged and
  ignored. Invalid kill-switch state must choose the safest state.
- The paper broker does not model partial fills, borrow, margin, halts, latency,
  or realistic impact.
- Environment actions for urgency and stop distance are not faithfully mapped
  into live execution.
- The current loss-streak metric uses account-equity polling rather than closed
  losing trades.
- The “semantic panic” latent slice does not correspond cleanly to the fused
  modality layout; corruption should occur before fusion or be named generic
  feature drift.
- Uncertainty still needs out-of-sample calibration, coverage monitoring,
  ensemble disagreement, and conformal risk bounds.
- Model promotion needs high-confidence off-policy evaluation and a signed,
  atomic registry workflow.

Until these are closed, the correct operating modes are synthetic, historical,
shadow live, and broker paper only.

## Research and operational basis

- [Adaptive Conformal Inference Under Distribution Shift](https://papers.neurips.cc/paper_files/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html)
- [Online conformal prediction with decaying step sizes](https://proceedings.mlr.press/v235/angelopoulos24a.html)
- [High Confidence Policy Improvement](https://proceedings.mlr.press/v37/thomas15.pdf)
- [High-Confidence Off-Policy Evaluation](https://ojs.aaai.org/index.php/AAAI/article/view/9541)
- [Deep Ensembles](https://papers.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html)
- [NIST AI Risk Management Framework](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-ai-rmf-10)
- [Alpaca paper/live differences](https://alpaca.markets/support/difference-paper-live-trading)
- [Alpaca automated trading risks](https://files.alpaca.markets/disclosures/library/RisksAutoTrading.pdf)
