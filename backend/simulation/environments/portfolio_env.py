# backend/simulation/environments/portfolio_env.py
"""Multi-asset portfolio environment — diversification as a learnable edge.

The single-asset :class:`~backend.simulation.environments.base_env.LuminaTradingEnv`
can, at best, *match* a buy-and-hold of its one asset (no leverage → the best
exposure is fully long). Beating it needs market-timing, which is near-impossible
on daily bars. A **portfolio** changes the game: by allocating across N assets and
rebalancing, an agent can beat naive equal-weight buy-and-hold on a risk-adjusted
basis — a genuine, learnable edge, and the original "diversify the revenues" idea.

Per-asset shared-policy design
==============================
The env exposes one row per asset, so the *existing* single-asset policy
(``PolicyNetwork`` 260→4) is applied per asset via ``PPOAgent.act_batch`` — no new
network. Each step:

* obs is ``(N, 260)``: each asset's 256-d ``market_state`` + 4 portfolio features
  ``[weight, equity/capital, drawdown, progress]``.
* action is ``(N, 4)``: the single-asset action per asset; ``direction·size`` is
  read as that asset's *desired exposure*.
* the env normalises desired exposures into portfolio weights under a no-leverage
  budget (long-only: ``Σ wᵢ ≤ 1``, the remainder in cash), settles the portfolio
  PnL across all assets, charges rebalancing cost, and returns the **shared**
  portfolio reward to every asset-row (standard shared-reward multi-agent PPO).

Reward
======
Benchmark-relative (default) scores **excess return over equal-weight buy-and-hold**
of the same N assets, so matching naive diversification ≈ 0 and only genuine
allocation/timing skill scores positive — the acceptance bar certifies real alpha.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.config.constants import ACTION_DIM, NEXUS_OUTPUT_DIM


def decode_portfolio_weights(
    actions: np.ndarray,
    *,
    allocation: str = "softmax",
    softmax_temperature: float = 0.5,
    long_only: bool = True,
) -> np.ndarray:
    """Decode ``(N, ACTION_DIM)`` actions into portfolio weights.

    The single source of truth for the action → weights mapping, shared by both
    the training env and serving-time inference so they can never drift apart
    (train/serve skew). ``scoreᵢ = directionᵢ · size_factorᵢ`` is asset i's tilt.

    ``"softmax"``: fully invested, ``wᵢ = softmax(scoreᵢ / τ)`` — a zero-signal
    action yields a uniform (equal-weight) allocation, no all-cash basin.
    ``"budget"``: long-only ``Σ wᵢ ≤ 1`` with the remainder in cash (legacy).
    """
    direction = np.clip(actions[:, 0], -1.0, 1.0)
    size_factor = (np.clip(actions[:, 2], -1.0, 1.0) + 1.0) * 0.5  # [0, 1]
    score = direction * size_factor

    if allocation == "softmax":
        tau = max(softmax_temperature, 1e-6)
        z = score / tau
        z = z - z.max()  # numerical stability; shift-invariant
        w = np.exp(z)
        return (w / w.sum()).astype(np.float64)

    desired = score
    if long_only:
        desired = np.clip(desired, 0.0, None)
    total = np.abs(desired).sum()
    if total > 1.0:
        desired = desired / total  # scale down to the no-leverage budget
    return desired.astype(np.float64)


@dataclass
class PortfolioEnvConfig:
    """Hyper-parameters for the multi-asset portfolio env."""

    initial_capital: float = 100.0
    base_slippage_bps: float = 2.0
    commission_bps: float = 1.0
    reward_scaling: float = 100.0
    max_drawdown_pct: float = 0.50
    terminate_on_max_drawdown: bool = False
    benchmark_relative_reward: bool = True
    """Reward excess return over equal-weight buy-and-hold of the N assets."""
    reward_mode: str = "excess_return"
    """``"excess_return"`` (default) rewards the raw (excess) return — blind to
    risk, so on correlated assets equal-weight is a zero-variance fixed point.
    ``"differential_sharpe"`` rewards the marginal contribution of each step's
    (excess) return to the running Sharpe ratio (Moody & Saffell), so genuine
    *risk-adjusted* tilts — i.e. real diversification — score positive."""
    sharpe_eta: float = 0.01
    """EMA adaptation rate for the differential-Sharpe running moments."""
    sharpe_warmup: int = 20
    """Steps emitting 0 reward while the Sharpe moments stabilise (avoids the
    ``denom → 0`` blow-up at the start of a life)."""
    turnover_penalty_coef: float = 0.0
    """Anti-churn penalty as a multiple of the realistic rebalancing cost."""
    long_only: bool = True
    """Long-only with no leverage (``Σ wᵢ ≤ 1``). Shorting is out of scope."""
    allocation: str = "softmax"
    """Weight decode. ``"softmax"`` (default) is always fully invested: weights
    are ``softmax(score / temperature)`` over per-asset scores, so a zero-signal
    policy lands exactly on equal-weight and there is no all-cash basin to get
    trapped in. ``"budget"`` is the legacy long-only ``Σ wᵢ ≤ 1`` decode (kept
    for ablations; prone to collapsing into cash)."""
    softmax_temperature: float = 0.5
    """Lower → sharper tilts (more concentration); higher → closer to uniform."""
    observation_lag_steps: int = 0
    """Data-appearance delay in bars (perceive market_state from t-k)."""


class _DifferentialSharpe:
    """Online differential Sharpe ratio (Moody & Saffell, 1998).

    Maintains EMAs of the return (``A``) and squared return (``B``) and emits, per
    step, ``D_t`` — the first-order change in the Sharpe ratio attributable to the
    current return. ``D_t`` is large when a return is both high *and* low-variance,
    so maximising ``Σ D_t`` maximises the realised Sharpe. A short warm-up returns
    0 while the moments settle (the denominator is ~0 for the first few samples).
    """

    def __init__(self, eta: float = 0.01, warmup: int = 20) -> None:
        self.eta = float(eta)
        self.warmup = int(warmup)
        self.reset()

    def reset(self) -> None:
        self._a = 0.0
        self._b = 0.0
        self._n = 0

    def update(self, ret: float) -> float:
        r = float(ret)
        a_prev, b_prev = self._a, self._b  # moments from t-1 drive D_t
        delta_a = r - a_prev
        delta_b = r * r - b_prev
        var = b_prev - a_prev * a_prev
        self._a = a_prev + self.eta * delta_a
        self._b = b_prev + self.eta * delta_b
        self._n += 1
        if self._n <= self.warmup or var <= 1e-12:
            return 0.0
        d = (b_prev * delta_a - 0.5 * a_prev * delta_b) / (var**1.5)
        # Guard against residual early-life spikes.
        return float(np.clip(d, -10.0, 10.0))


class PortfolioTradingEnv:
    """Allocate capital across N assets; reward = (excess) portfolio return.

    Parameters
    ----------
    portfolio_generator : iterator
        Yields portfolio-episode dicts with keys:
            ``prices``        : (N, T) float
            ``market_states`` : (N, T, NEXUS_OUTPUT_DIM) float
            ``volatility``    : (N, T) float   (optional)
            ``tickers``       : list[str]      (optional, for info)
            ``timestamps``    : (T,) datetime64 (optional)
    config : PortfolioEnvConfig | None
    """

    def __init__(
        self, portfolio_generator, config: PortfolioEnvConfig | None = None
    ):
        self.gen = portfolio_generator
        self.config = config or PortfolioEnvConfig()
        self.obs_dim = NEXUS_OUTPUT_DIM + 4
        self.action_dim = ACTION_DIM
        self._episode: dict[str, Any] | None = None
        self._t = 0
        self._n_assets = 0
        self._weights = np.zeros(0, dtype=np.float64)
        self._equity = self.config.initial_capital
        self._peak_equity = self.config.initial_capital
        self._dsr = _DifferentialSharpe(
            eta=self.config.sharpe_eta, warmup=self.config.sharpe_warmup
        )

    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            np.random.seed(seed)
        self._episode = next(iter(self.gen))
        self._n_assets = self._episode["prices"].shape[0]
        self._t = 0
        self._weights = np.zeros(self._n_assets, dtype=np.float64)
        self._equity = self.config.initial_capital
        self._peak_equity = self.config.initial_capital
        self._dsr.reset()
        return self._build_obs(), {}

    # ------------------------------------------------------------------
    def _build_obs(self) -> np.ndarray:
        ep = self._episode
        assert ep is not None
        n_steps = ep["prices"].shape[1]
        perceived_t = max(self._t - self.config.observation_lag_steps, 0)
        market = ep["market_states"][:, perceived_t, :].astype(
            np.float32
        )  # (N, 256)
        eq_norm = self._equity / self.config.initial_capital
        drawdown = 1.0 - self._equity / max(self._peak_equity, 1e-9)
        progress = self._t / max(n_steps - 1, 1)
        portfolio = np.stack(
            [
                self._weights.astype(np.float32),
                np.full(self._n_assets, eq_norm, dtype=np.float32),
                np.full(self._n_assets, drawdown, dtype=np.float32),
                np.full(self._n_assets, progress, dtype=np.float32),
            ],
            axis=1,
        )  # (N, 4)
        return np.concatenate([market, portfolio], axis=1)  # (N, 260)

    # ------------------------------------------------------------------
    def _target_weights(self, actions: np.ndarray) -> np.ndarray:
        """Decode (N, 4) actions into portfolio weights (see module function)."""
        return decode_portfolio_weights(
            actions,
            allocation=self.config.allocation,
            softmax_temperature=self.config.softmax_temperature,
            long_only=self.config.long_only,
        )

    # ------------------------------------------------------------------
    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, bool, bool, dict]:
        ep = self._episode
        assert ep is not None
        prices = ep["prices"]
        n_steps = prices.shape[1]
        next_t = min(self._t + 1, n_steps - 1)

        target = self._target_weights(actions)
        # Per-asset one-step returns.
        price_now = prices[:, self._t].astype(np.float64)
        price_next = prices[:, next_t].astype(np.float64)
        rets = np.where(
            price_now > 0, (price_next - price_now) / price_now, 0.0
        )

        # Rebalancing cost on the traded weight change.
        slippage = self.config.base_slippage_bps / 1e4
        commission = self.config.commission_bps / 1e4
        turnover = float(np.abs(target - self._weights).sum())
        cost = turnover * self._equity * (slippage + commission)

        portfolio_return = float(np.dot(target, rets))
        # Equal-weight, fully-invested buy-and-hold of the N assets.
        benchmark_return = float(np.mean(rets))

        equity_before = self._equity
        pnl = equity_before * portfolio_return
        self._equity += pnl - cost
        self._peak_equity = max(self._peak_equity, self._equity)
        self._weights = target

        # --- Reward (shared across all asset-rows) ---------------------
        if self.config.benchmark_relative_reward:
            core_return = portfolio_return - benchmark_return
        else:
            core_return = portfolio_return
        if self.config.reward_mode == "differential_sharpe":
            # Risk-adjusted: marginal contribution to the running Sharpe of the
            # (excess) return stream. Variance reduction now scores.
            reward_signal = self._dsr.update(core_return)
        else:
            reward_signal = core_return
        cost_rate = cost / max(equity_before, 1e-9)
        turnover_pen = (
            self.config.turnover_penalty_coef
            * self.config.reward_scaling
            * cost_rate
        )
        reward = self.config.reward_scaling * reward_signal - turnover_pen
        reward_vec = np.full(self._n_assets, reward, dtype=np.float32)

        drawdown = 1.0 - self._equity / self._peak_equity
        terminated = (
            self.config.terminate_on_max_drawdown
            and drawdown > self.config.max_drawdown_pct
        )
        truncated = next_t >= n_steps - 1
        self._t = next_t

        info = {
            "equity": self._equity,
            "weights": self._weights.copy(),
            "portfolio_return": portfolio_return,
            "benchmark_return": benchmark_return,
            "excess_return": portfolio_return - benchmark_return,
            "turnover": turnover,
            "cost": cost,
            "drawdown": drawdown,
            "cash_weight": float(max(0.0, 1.0 - self._weights.sum())),
        }
        return self._build_obs(), reward_vec, terminated, truncated, info
