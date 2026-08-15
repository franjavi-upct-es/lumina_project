#!/usr/bin/env bash
#
# Full Lumina training pipeline.
#
# Runs the two training stages end-to-end against a populated TimescaleDB:
#
#   1. Encoders  — train the 9-feature TFT + Deep Fusion Nexus on ohlcv_1m
#                  bars (backend.perception.temporal.trainer). These are the
#                  frozen encoders the agent's real-data path replays windows
#                  through, written to models/temporal/ and models/fusion/.
#   2. Agent     — run the full Spartan curriculum (BC -> DR -> Sharpe) on
#                  real market states recovered through those encoders
#                  (scripts.train_agent --use-historical). Final checkpoint
#                  lands at models/agent/final.pt.
#
# The encoder stage is what makes the agent's --use-historical mode work, so
# by default we train encoders first and then the agent against them. Set
# SKIP_ENCODERS=1 to reuse existing encoder checkpoints, or TRAINING_MODE=synthetic
# to skip encoders entirely and train the agent on synthetic episodes.
#
# Tunables (env vars, with defaults):
#   TRAINING_MODE     historical | synthetic            (default: historical)
#   SKIP_ENCODERS     1 to reuse existing encoders       (default: unset)
#   TICKERS           space-separated tickers; empty =
#                     every ticker in ohlcv_1m          (default: all tickers)
#   ENC_FREQ          encoder bar cadence (1m/5m/1h/1d)   (default: 1d)
#   ENC_WINDOW_BARS   encoder feature window, in bars     (default: 240)
#   ENC_HORIZON_BARS  encoder forward-return horizon      (default: 5)
#   ENC_N_WINDOWS     number of encoder training windows  (default: 2000)
#   ENC_EPOCHS        encoder training epochs             (default: 30)
#   BC_EPOCHS         agent behavioural-cloning epochs    (default: 20)
#   EPISODES_DR       agent domain-randomisation episodes (default: 500)
#   EPISODES_SHARPE   agent Sharpe-optimisation episodes  (default: 1000)
#   CACHE_ENCODED_WINDOWS  1 to memoize encoded windows   (default: 1)
#   PER_TIMESTEP_ENCODING  1 for per-bar market_state      (default: 0)
#   DEVICE            force 'cuda' or 'cpu' (default: auto-probe)
#   REDIS_URL / TIMESCALE_URL   service URLs (defaults below)
#
# By default both stages train across *every* ticker present in ohlcv_1m: the
# encoder samples windows from all of them, and the agent's episode generator
# discovers the same universe from the DB. Set TICKERS to restrict the universe.
#
# Any extra CLI args are forwarded to the agent training stage, e.g.:
#   scripts/train.sh --bc-dataset data/feedback.npz
#
set -euo pipefail

REDIS_URL="${REDIS_URL:-redis://localhost:6379/0}"
TIMESCALE_URL="${TIMESCALE_URL:-postgresql://lumina:lumina@localhost:5432/lumina}"
export REDIS_URL TIMESCALE_URL

# Let the CUDA caching allocator grow/shrink segments instead of pre-reserving
# fixed blocks. This avoids fragmentation OOMs on small (8 GB) GPUs where free
# memory exists but is split across unusable gaps. Override to tune further,
# e.g. PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:128".
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

TRAINING_MODE="${TRAINING_MODE:-historical}"
TICKERS="${TICKERS:-}"
ENC_FREQ="${ENC_FREQ:-1d}"
ENC_WINDOW_BARS="${ENC_WINDOW_BARS:-240}"
ENC_HORIZON_BARS="${ENC_HORIZON_BARS:-5}"
ENC_N_WINDOWS="${ENC_N_WINDOWS:-2000}"
ENC_EPOCHS="${ENC_EPOCHS:-30}"
BC_EPOCHS="${BC_EPOCHS:-20}"
EPISODES_DR="${EPISODES_DR:-500}"
EPISODES_SHARPE="${EPISODES_SHARPE:-1000}"

# Lifelong-mode tunables (see scripts/train_agent.py --lifelong). When LIFELONG=1
# the agent trains on one continuous single-ticker life over [START, END]
# starting from INITIAL_CAPITAL with an OBS_LAG_STEPS data-appearance delay.
LIFELONG="${LIFELONG:-0}"
START="${START:-}"
END="${END:-}"
INITIAL_CAPITAL="${INITIAL_CAPITAL:-}"
OBS_LAG_STEPS="${OBS_LAG_STEPS:-}"

device_flag=()
if [[ -n "${DEVICE:-}" ]]; then
    device_flag=(--device "${DEVICE}")
fi

# When TICKERS is empty, pass no --tickers flag so both stages auto-discover the
# full universe from ohlcv_1m. When set, restrict to the given tickers.
ticker_flag=()
if [[ -n "${TICKERS}" ]]; then
    # shellcheck disable=SC2206  # intentional word-split into one arg per ticker
    ticker_flag=(--tickers ${TICKERS})
fi

# Encoded-window cache for the agent stage (on by default).
cache_flag=()
if [[ "${CACHE_ENCODED_WINDOWS:-1}" == "1" ]]; then
    cache_flag=(--cache-encoded-windows)
fi

# Per-timestep market_state encoding (experimental; off by default).
per_timestep_flag=()
if [[ "${PER_TIMESTEP_ENCODING:-0}" == "1" ]]; then
    per_timestep_flag=(--per-timestep-encoding)
fi

# Performance: keep the frozen encoders on CPU (free VRAM for the agent) and
# overlap their encode with GPU training via a background episode prefetch.
# NUM_ENVS unset => train_agent auto-picks (8 on CUDA, 1 on CPU); set it to
# override (e.g. NUM_ENVS=1 forces the single-env loop).
perf_flag=()
if [[ -n "${ENCODER_DEVICE:-}" ]]; then
    perf_flag+=(--encoder-device "${ENCODER_DEVICE}")
fi
if [[ -n "${PREFETCH_EPISODES:-}" ]]; then
    perf_flag+=(--prefetch-episodes "${PREFETCH_EPISODES}")
fi
if [[ -n "${NUM_ENVS:-}" ]]; then
    perf_flag+=(--num-envs "${NUM_ENVS}")
fi
if [[ -n "${TURNOVER_PENALTY:-}" ]]; then
    perf_flag+=(--turnover-penalty "${TURNOVER_PENALTY}")
fi
if [[ "${BENCHMARK_RELATIVE:-0}" == "1" ]]; then
    perf_flag+=(--benchmark-relative)
fi

# Encoder/agent date window (used by both stages when set). Lifelong runs set
# these to e.g. 1970-01-01 so the encoders see the same era as the agent.
enc_date_flag=()
if [[ -n "${START}" ]]; then
    enc_date_flag+=(--start "${START}")
fi
if [[ -n "${END}" ]]; then
    enc_date_flag+=(--end "${END}")
fi

# Lifelong agent flags. LIFELONG=1 implies --use-historical inside train_agent.
lifelong_flag=()
if [[ "${LIFELONG}" == "1" ]]; then
    if [[ -z "${TICKERS}" ]]; then
        echo "ERROR: LIFELONG=1 requires TICKERS to name a single ticker (e.g. TICKERS=IBM)." >&2
        exit 2
    fi
    # First token of TICKERS is the primary ticker; the full list is the
    # lifelong training universe (each episode = a random company's life).
    lifelong_ticker="${TICKERS%% *}"
    lifelong_flag=(--lifelong --ticker "${lifelong_ticker}")
    # shellcheck disable=SC2206  # intentional word-split into one arg per ticker
    lifelong_flag+=(--lifelong-tickers ${TICKERS})
    lifelong_flag+=("${enc_date_flag[@]}")
    if [[ -n "${INITIAL_CAPITAL}" ]]; then
        lifelong_flag+=(--initial-capital "${INITIAL_CAPITAL}")
    fi
    if [[ -n "${OBS_LAG_STEPS}" ]]; then
        lifelong_flag+=(--observation-lag-steps "${OBS_LAG_STEPS}")
    fi
fi

echo "=========================================================="
echo " Lumina full training pipeline (mode=${TRAINING_MODE})"
echo "=========================================================="

if [[ "${TRAINING_MODE}" == "historical" ]]; then
    # Pre-flight: historical mode silently falls back to synthetic episodes when
    # the store is empty, so fail loudly here instead of training on noise. When
    # we're about to train encoders, also require the configured TICKERS to be
    # present (the encoder stage queries them directly); the agent stage only
    # needs the store non-empty (it discovers tickers from the DB).
    echo "[pre-flight] Verifying TimescaleDB has training data..."
    if [[ "${SKIP_ENCODERS:-0}" == "1" ]]; then
        # Agent stage discovers tickers from the DB; only need a non-empty store.
        uv run python -m scripts.check_training_data
    else
        # Encoder stage queries the configured tickers; verify they exist
        # (ticker_flag is empty when training the full universe).
        uv run python -m scripts.check_training_data "${ticker_flag[@]}"
    fi

    if [[ "${SKIP_ENCODERS:-0}" == "1" ]]; then
        echo "[1/2] Encoders: SKIP_ENCODERS=1, reusing existing checkpoints."
    else
        echo "[1/2] Training TFT + Nexus encoders (tickers=${TICKERS:-<all>}, freq=${ENC_FREQ})..."
        uv run python -m backend.perception.temporal.trainer \
            "${ticker_flag[@]}" \
            "${enc_date_flag[@]}" \
            --freq "${ENC_FREQ}" \
            --window-bars "${ENC_WINDOW_BARS}" \
            --horizon-bars "${ENC_HORIZON_BARS}" \
            --n-windows "${ENC_N_WINDOWS}" \
            --epochs "${ENC_EPOCHS}" \
            "${device_flag[@]}"
    fi

    echo "[2/2] Training Spartan curriculum on real market states..."
    uv run python -m scripts.train_agent \
        --use-historical \
        --bc-epochs "${BC_EPOCHS}" \
        --episodes-dr "${EPISODES_DR}" \
        --episodes-sharpe "${EPISODES_SHARPE}" \
        "${cache_flag[@]}" \
        "${per_timestep_flag[@]}" \
        "${perf_flag[@]}" \
        "${lifelong_flag[@]}" \
        "${device_flag[@]}" \
        "$@"
else
    echo "[1/1] Training Spartan curriculum on synthetic episodes..."
    uv run python -m scripts.train_agent \
        --bc-epochs "${BC_EPOCHS}" \
        --episodes-dr "${EPISODES_DR}" \
        --episodes-sharpe "${EPISODES_SHARPE}" \
        "${perf_flag[@]}" \
        "${device_flag[@]}" \
        "$@"
fi

echo "=========================================================="
echo " Training pipeline complete."
echo " Final agent checkpoint: models/agent/final.pt"
echo " Run metadata:           models/agent/manifest.json"
echo "=========================================================="
