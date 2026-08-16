# Execution Engine and Safety System

??? note "Relevant source files"

    - [gh:backend/integration/agent_loop.py]
    - [gh:backend/execution/orchestrator.py]
    - [gh:backend/execution/broker/base.py]
    - [gh:backend/execution/safety/arbitrator.py]
    - [gh:backend/execution/safety/kill_switch.py]
    - [gh:backend/execution/safety/risk_monitor.py]

The execution layer turns a 4-D agent action into a broker order only after
hard safety checks. The currently wired live path is `LiveAgentLoop`: it reads
an assembled market state and latest price from Redis, adds portfolio context,
runs the frozen policy, and sends the result to `ExecutionOrchestrator`.

`PaperTradingRunner` is not this composed live path. It is a lifecycle scaffold
that fails closed unless heartbeat-only smoke-test mode is explicitly enabled.
It does not start collectors, encoders, fusion, agent inference, or order
execution.

## Implemented execution path

```mermaid
flowchart LR
    RedisState["Redis market state + latest tick"]
    LiveAgentLoop
    PPOAgent["PPOAgent.act() / deliberate()"]
    Orchestrator["ExecutionOrchestrator.execute()"]
    KillSwitch["Redis KillSwitch"]
    Arbitrator["SafetyArbitrator.evaluate()"]
    Broker["BaseBroker"]

    RedisState --> LiveAgentLoop --> PPOAgent --> Orchestrator
    KillSwitch --> Orchestrator
    Orchestrator --> Arbitrator
    Arbitrator --> Orchestrator --> Broker
```

The orchestrator reads the broker account, converts the current position to an
equity fraction, and evaluates the raw action against every configured safety
rule. An approved target is decoded from direction and sizing. A veto either
holds or closes the position according to `SafetyConfig.force_close_on_veto`.
The difference between target and current notional determines order side and
quantity.

Urgency and stop distance are part of the shared action vocabulary, but the
current orchestrator submits through the broker's market-order contract and
does not create limit or stop orders. See
[Execution Orchestrator and Broker Adapters](orchestrator.md) for the exact
implemented behavior and limitations.

## Broker adapters

`BaseBroker` defines these asynchronous operations:

- `submit_order()` and `cancel_order()`
- `get_account()` and `get_positions()`
- `liquidate_all()`
- `health_check()`

`BROKER_MODE=paper` selects the local deterministic `PaperBroker`;
`BROKER_MODE=alpaca` selects `AlpacaBroker`. The process-local broker factory
caches the selected adapter.

## Safety system

`SafetyArbitrator` evaluates seven default rules: kill-switch state, maximum
drawdown, uncertainty, position limit, per-trade size, uncertain position
flips, and consecutive losses. Approval is unanimous: any rule can veto the
action.

The Redis-backed kill switch has three states:

- `NORMAL`: safety rules may approve new exposure.
- `CLOSE_ONLY`: the kill-switch rule permits only position-reducing actions.
- `LIQUIDATE_ALL`: the orchestrator calls `broker.liquidate_all()` immediately.

Redis pub/sub mirrors `LIQUIDATE_ALL` into a process-local latch so live loops
can stop before inference. This is a low-latency notification path, not a fixed
latency guarantee. The orchestrator still reads the canonical Redis value on
every execution attempt.

See [Safety System: Arbitrator, Rules, and Kill Switch](safety_system.md) for
rule semantics, propagation, metrics, and operational caveats.

## Operator API

Both endpoints require the configured API key when authentication is enabled.

| Endpoint | Method | Behavior |
| --- | --- | --- |
| `/api/risk/kill-switch` | `GET` | Return the current Redis-backed state. |
| `/api/risk/kill-switch` | `POST` | Set `NORMAL`, `CLOSE_ONLY`, or `LIQUIDATE_ALL` and publish the transition. |

The response timestamp is the API response time; the current implementation
does not persist the original transition timestamp.

## Deployment status

The execution primitives, live agent loop, broker selection, risk monitor, and
kill-switch listener are implemented and tested independently. A single daemon
that owns the complete collector-to-broker lifecycle is still missing. Until
that composition exists, deploy the data/fusion services and
`backend.integration.agent_loop` as explicit supervised processes; do not use
the heartbeat-only paper runner as evidence that trading is active.
