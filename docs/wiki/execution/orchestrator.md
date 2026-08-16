# Execution Orchestrator and Broker Adapters

??? note "Relevant source files"

    - [gh:backend/integration/agent_loop.py]
    - [gh:backend/integration/e2e_loop.py]
    - [gh:backend/execution/orchestrator.py]
    - [gh:backend/execution/broker/base.py]
    - [gh:backend/execution/broker/factory.py]
    - [gh:backend/execution/broker/paper_adapter.py]
    - [gh:backend/execution/broker/alpaca_adapter.py]

`ExecutionOrchestrator` is the only execution-layer component that translates
an agent decision into a broker order. It receives the raw action, current
uncertainty, and latest tradable price from a live loop. It does not run the
agent or fetch market data itself.

## Action-to-order sequence

For each ticker, `execute()` performs the following steps:

1. Validate the action as a NumPy array and fetch `broker.get_account()`.
2. Mark the current quantity at `latest_price` and express it as a fraction of
   account equity.
3. Read the canonical Redis-backed kill-switch state.
4. If the state is `LIQUIDATE_ALL`, call `broker.liquidate_all()` and return a
   rejected safety decision without submitting a new target order.
5. Build `SafetyContext` from the raw action, exposure, equity, peak equity,
   uncertainty, kill-switch state, and loss streak.
6. Call `SafetyArbitrator.evaluate()`. A veto normally targets zero exposure
   when a position is open; otherwise it holds the existing exposure.
7. Decode an approved target as `direction × size_factor`, where
   `size_factor = (sizing + 1) / 2`.
8. Convert the target-current notional difference into side and quantity, then
   call `broker.submit_order()` with a unique client order ID.

```mermaid
flowchart TB
    Action["4-D action + uncertainty + price"] --> Account["broker.get_account()"]
    Account --> Switch{"LIQUIDATE_ALL?"}
    Switch -->|yes| Liquidate["broker.liquidate_all()"]
    Switch -->|no| Context["Build SafetyContext"]
    Context --> Rules["SafetyArbitrator.evaluate()"]
    Rules --> Target["Approved target or safe veto target"]
    Target --> Delta["Target notional - current notional"]
    Delta --> Submit["broker.submit_order()"]
```

No separate `PositionSizer` class exists. Sizing is implemented directly from
account equity, the target position fraction, current marked notional, and the
latest price.

## Action vocabulary and current coverage

| Index | Name | Current execution behavior |
| --- | --- | --- |
| `0` | direction | Clipped to `[-1, 1]` and used in target exposure. |
| `1` | urgency | Available to safety rules but not used to select an order type. |
| `2` | sizing | Mapped from `[-1, 1]` to `[0, 1]` and multiplied by direction. |
| `3` | stop distance | Available to safety rules but no live stop order is created. |

This differs from `LuminaTradingEnv`, where urgency changes simulated slippage
and stop distance controls the simulated trailing stop. Closing that train/live
gap requires extending the broker contract and adapters with explicit order
type and stop-management semantics.

## Broker contract

`BaseBroker` exposes:

- `submit_order(ticker, qty, side, client_order_id)`
- `cancel_order(client_order_id)`
- `get_account()`
- `get_positions()`
- `liquidate_all()`
- `health_check()`

`get_account()` returns `AccountSnapshot`, including equity, cash, buying
power, and a ticker-to-`Position` mapping. There are no `get_position()` or
`get_account_snapshot()` methods.

## Adapter selection

`backend.execution.broker.factory.get_broker()` selects and caches one adapter
per process:

- `BROKER_MODE=paper` creates `PaperBroker`.
- `BROKER_MODE=alpaca` creates `AlpacaBroker`; `ALPACA_PAPER` chooses Alpaca's
  paper or live account endpoint.

Changing `BROKER_MODE` after the first factory call does not replace the cached
adapter. `reset_broker_singleton()` exists for isolated tests.

### PaperBroker

`PaperBroker` fills locally against prices supplied through `update_price()`.
It applies configured slippage and commission, maintains cash and positions in
memory, rejects buys without enough cash, and supports deterministic
liquidation. State is lost on process restart and the implementation is not an
exchange simulator.

### AlpacaBroker

`AlpacaBroker` submits day market orders through the Alpaca SDK, maps account
and position responses into the common dataclasses, and uses Alpaca's
close-all-positions operation for liquidation. The adapter currently calls the
synchronous SDK from asynchronous methods, so production deployment should
measure event-loop blocking and add thread offloading or an async client if it
is material.

## Runtime composition

`backend.integration.agent_loop` composes the agent, broker, arbitrator,
kill-switch listener, execution orchestrator, and risk monitor. It expects
another process to populate Redis market-state and latest-price keys.

`backend.paper_trading.runner.PaperTradingRunner` is only a shutdown/lifecycle
scaffold. By default it raises instead of starting a dummy trading service. The
`LUMINA_PAPER_TRADING_HEARTBEAT_ONLY=1` override starts only a heartbeat for
wiring tests and must not be used as a production readiness signal.
