# Makefile
# Lumina V3 — common development tasks.

UV ?= uv
UV_RUN := $(UV) run
LOCAL_REDIS_URL ?= redis://localhost:6379/0
LOCAL_TIMESCALE_URL ?= postgresql://lumina:lumina@localhost:5432/lumina

.PHONY: help install dev test test-unit test-integration format lint type openapi \
        migrate seed-demo up up-8gb up-blackwell down restart logs ps clean \
        docker-build docker-build-api docker-build-data \
        docker-build-perception docker-build-brain docker-build-brain-blackwell \
        docker-build-frontend backfill-yfinance backfill-polygon run-arena train \
        build-bc-dataset train-bc bc-cv deploy \
        backfill-lifelong train-lifelong run-lifelong train-portfolio run-portfolio \
        infer-portfolio experiments-portfolio

help:
	@echo "Lumina V3 — available targets:"
	@echo ""
	@echo "  Local development:"
	@echo "    install              uv sync --all-extras"
	@echo "    dev                  uv run uvicorn with hot reload on :8000"
	@echo "    test                 uv run pytest full suite"
	@echo "    test-unit            uv run pytest fast tests only"
	@echo "    test-integration     uv run pytest integration tests"
	@echo "    format               uv run ruff format ."
	@echo "    lint                 uv run ruff check + uv run ruff format --check"
	@echo "    type                 uv run mypy backend"
	@echo "    migrate              uv run alembic upgrade head"
	@echo "    deploy               build all images, migrate, and start services"
	@echo ""
	@echo "  Docker — build:"
	@echo "    docker-build                     all service images (including frontend)"
	@echo "    docker-build-api                 API image only"
	@echo "    docker-build-data                data-engine image only"
	@echo "    docker-build-perception          perception image only"
	@echo "    docker-build-brain               brain image (CUDA 12.4)"
	@echo "    docker-build-brain-blackwell     brain image (CUDA 12.8 for Blackwell)"
	@echo "    docker-build-frontend            frontend dashboard image only"
	@echo ""
	@echo "  Docker — run:"
	@echo "    up                   full stack (default)"
	@echo "    up-8gb               full stack with semantic on CPU (8GB GPUs)"
	@echo "    up-blackwell         full stack with Blackwell brain image"
	@echo "    down                 stop services (preserve volumes)"
	@echo "    logs                 tail logs across all services"
	@echo "    ps                   show service status"
	@echo ""
	@echo "  Data + Simulation:"
	@echo "    backfill-yfinance    daily bars (free)"
	@echo "    backfill-polygon     1-min bars (paid)"
	@echo "    run-arena            execute a Spartan Arena simulation run"
	@echo "    train                full training pipeline (encoders + Spartan curriculum)"
	@echo "    build-bc-dataset     build a versioned BC dataset from real episodes"
	@echo "    train-bc             train + evaluate a BC policy (leave-tickers-out)"
	@echo "    bc-cv                leave-tickers-out CV generalisation gate (CI)"
	@echo ""
	@echo "  Lifelong ($$100 in the 1970s, one company, one life):"
	@echo "    backfill-lifelong    backfill 1970s+ daily bars for LIFELONG_TICKER (IBM)"
	@echo "    train-lifelong       train the agent on one continuous lifelong episode"
	@echo "    run-lifelong         replay the trained agent through the $$100 life (story)"

install:
	$(UV) sync --all-extras

dev:
	REDIS_URL=$(LOCAL_REDIS_URL) \
	TIMESCALE_URL=$(LOCAL_TIMESCALE_URL) \
	$(UV_RUN) uvicorn backend.api.main:app --reload --port 8000

test:
	$(UV_RUN) pytest -v

test-unit:
	$(UV_RUN) pytest -v -m "not integration"

test-integration:
	$(UV_RUN) pytest -v -m "integration"

format:
	$(UV_RUN) ruff format .

lint:
	$(UV_RUN) ruff check backend tests scripts
	$(UV_RUN) ruff format --check .

type:
	$(UV_RUN) mypy backend

# Regenerate the TypeScript API client from the backend OpenAPI schema.
# Run after any change to backend/api/schemas.py or route signatures so the
# frontend types in frontend/src/types/api.generated.ts stay in sync.
openapi:
	$(UV_RUN) python scripts/dump_openapi.py
	cd frontend && npm run gen:api

migrate:
	REDIS_URL=$(LOCAL_REDIS_URL) \
	TIMESCALE_URL=$(LOCAL_TIMESCALE_URL) \
	$(UV_RUN) alembic upgrade head

seed-demo:
	REDIS_URL=$(LOCAL_REDIS_URL) \
	TIMESCALE_URL=$(LOCAL_TIMESCALE_URL) \
	$(UV_RUN) python -m scripts.seed_demo

deploy:
	bash scripts/deploy.sh

# ----- Docker — build -----------------------------------------------------
docker-build: docker-build-api docker-build-data docker-build-perception docker-build-brain docker-build-frontend

docker-build-api:
	docker build -f docker/Dockerfile.api  -t lumina/api:latest         .

docker-build-data:
	docker build -f docker/Dockerfile.data -t lumina/data:latest        .

docker-build-perception:
	docker build -f docker/Dockerfile.perception -t lumina/perception:latest .

docker-build-brain:
	docker build -f docker/Dockerfile.brain -t lumina/brain:latest      .

docker-build-brain-blackwell:
	docker build -f docker/Dockerfile.brain.blackwell \
	             -t lumina/brain:blackwell .

docker-build-frontend:
	docker build -f docker/Dockerfile.frontend -t lumina/frontend:latest .

# ----- Docker — run -------------------------------------------------------
up:
	docker compose up -d

up-8gb:
	docker compose -f docker-compose.yml -f docker-compose.gpu-8gb.yml up -d

up-blackwell: docker-build-brain-blackwell
	BRAIN_IMAGE=lumina/brain:blackwell docker compose up -d

down:
	docker compose down

restart:
	docker compose restart

logs:
	docker compose logs -f

ps:
	docker compose ps

backfill-yfinance:
	REDIS_URL=$(LOCAL_REDIS_URL) \
	TIMESCALE_URL=$(LOCAL_TIMESCALE_URL) \
	$(UV_RUN) python -m scripts.backfill_historical --source yfinance \
	    --start 1900-01-01 --end 2025-12-31

backfill-polygon:
	REDIS_URL=$(LOCAL_REDIS_URL) \
	TIMESCALE_URL=$(LOCAL_TIMESCALE_URL) \
	$(UV_RUN) python -m scripts.backfill_historical --source polygon \
	    --start 1900-01-01 --end 2025-12-31

run-arena:
	$(UV_RUN) python scripts/run_arena.py \
	    --ticker AAPL --start 1900-01-01 --end 2024-01-01 \
	    --n-trajectories 10 --n-steps 200 --output-dir ./artifacts/arena

# Full training pipeline: trains the TFT + Nexus encoders, then runs the
# Spartan curriculum (BC -> DR -> Sharpe) on real market states recovered
# through them. Needs a populated TimescaleDB (run `make backfill-yfinance`
# first). Override stage params via env vars (see scripts/train.sh header),
# e.g. `make train EPISODES_SHARPE=2000`, or pass agent flags after `ARGS=`.
train:
	REDIS_URL=$(LOCAL_REDIS_URL) \
	TIMESCALE_URL=$(LOCAL_TIMESCALE_URL) \
	bash scripts/train.sh $(ARGS)

# ----- Behavioural-Cloning dataset platform -------------------------------
# Build a versioned, provenance-rich BC dataset from real episodes. Override
# knobs via ARGS, e.g. `make build-bc-dataset ARGS="--n-episodes 800"`.
BC_DATASET ?= artifacts/bc/dataset.parquet

build-bc-dataset:
	REDIS_URL=$(LOCAL_REDIS_URL) \
	TIMESCALE_URL=$(LOCAL_TIMESCALE_URL) \
	$(UV_RUN) python -m scripts.build_bc_dataset --output $(BC_DATASET) $(ARGS)

# Train + evaluate a BC policy on the dataset (leave-tickers-out hold-out).
train-bc:
	$(UV_RUN) python -m scripts.train_bc --dataset $(BC_DATASET) $(ARGS)

# Leave-tickers-out CV generalisation gate (CI). Fails if held-out direction
# accuracy does not beat the flat baseline by the configured margin.
bc-cv:
	$(UV_RUN) python -m scripts.train_bc --dataset $(BC_DATASET) --cv 10 $(ARGS)

# ----- Lifelong "human-like" run ($100 in the 1970s, one company) ---------
# Knobs (override on the command line):
LIFELONG_TICKER ?= IBM
# Training universe: each episode is a random company's full life, so the agent
# generalises instead of memorising one path. Defaults to the single ticker
# (non-breaking); set e.g. LIFELONG_TICKERS="IBM XOM GE KO PG T" (and re-run
# backfill-lifelong) for diversity, then narrate on a held-out name for a true
# out-of-sample test.
LIFELONG_TICKERS ?= $(LIFELONG_TICKER)
LIFELONG_START  ?= 1970-01-01
LIFELONG_END    ?= 2025-12-31
LIFELONG_CAPITAL ?= 100
LIFELONG_LAG    ?= 1
# Keep the frozen encoders on CPU so the agent gets the VRAM; the encode is
# memoised for a lifelong run so paying it once on CPU is cheap.
LIFELONG_ENCODER_DEVICE ?= cpu
# Anti-churn penalty as a MULTIPLE of the realistic per-trade cost (0 = off).
# Length-robust, so the same value is safe on the 14k-step lifelong episode.
# Try 1-10; too high makes the agent go inert.
LIFELONG_TURNOVER_PENALTY ?= 0
# Reward EXCESS return over buy-and-hold (1) instead of raw PnL (0). On by
# default for lifelong: the goal is to BEAT holding, so the gate should certify
# alpha, not bull-market drift. Set 0 for the original raw-PnL reward.
LIFELONG_BENCHMARK_RELATIVE ?= 1
# Override the uncertainty-gate engage threshold for the narrative run so the
# agent can actually 'doubt' (empty = use the gate default of 0.85). Try 0.3.
LIFELONG_UNCERTAINTY_THRESHOLD ?=

# Backfill the era's daily bars for the single lifelong ticker (these old
# names are not in the default modern-tech universe, so pass them explicitly).
backfill-lifelong:
	REDIS_URL=$(LOCAL_REDIS_URL) \
	TIMESCALE_URL=$(LOCAL_TIMESCALE_URL) \
	$(UV_RUN) python -m scripts.backfill_historical --source yfinance \
	    --tickers $(LIFELONG_TICKERS) \
	    --start $(LIFELONG_START) --end $(LIFELONG_END)

# Train on ONE continuous single-ticker life starting from $100 in the 1970s,
# with an OBS_LAG_STEPS data-appearance delay and no mid-life drawdown kill.
# Override stage sizes via env vars, e.g. `make train-lifelong EPISODES_SHARPE=200`.
train-lifelong:
	REDIS_URL=$(LOCAL_REDIS_URL) \
	TIMESCALE_URL=$(LOCAL_TIMESCALE_URL) \
	LIFELONG=1 TICKERS="$(LIFELONG_TICKERS)" \
	START=$(LIFELONG_START) END=$(LIFELONG_END) \
	INITIAL_CAPITAL=$(LIFELONG_CAPITAL) OBS_LAG_STEPS=$(LIFELONG_LAG) \
	ENCODER_DEVICE=$(LIFELONG_ENCODER_DEVICE) \
	TURNOVER_PENALTY=$(LIFELONG_TURNOVER_PENALTY) \
	BENCHMARK_RELATIVE=$(LIFELONG_BENCHMARK_RELATIVE) \
	bash scripts/train.sh $(ARGS)

# Replay the trained agent through the $100 life and narrate it.
run-lifelong:
	REDIS_URL=$(LOCAL_REDIS_URL) \
	TIMESCALE_URL=$(LOCAL_TIMESCALE_URL) \
	$(UV_RUN) python scripts/run_lifelong_sim.py \
	    --ticker $(LIFELONG_TICKER) --start $(LIFELONG_START) \
	    --end $(LIFELONG_END) --initial-capital $(LIFELONG_CAPITAL) \
	    --observation-lag-steps $(LIFELONG_LAG) \
	    --encoder-device $(LIFELONG_ENCODER_DEVICE) \
	    $(if $(LIFELONG_UNCERTAINTY_THRESHOLD),--uncertainty-threshold $(LIFELONG_UNCERTAINTY_THRESHOLD),) \
	    $(ARGS)

# Multi-asset portfolio: learn to ALLOCATE across several companies' lives and
# beat naive equal-weight buy-and-hold (diversification = a real, learnable edge,
# unlike single-asset timing). Backfill the universe first (backfill-lifelong
# with LIFELONG_TICKERS). Knobs: PORTFOLIO_UPDATES, PORTFOLIO_TURNOVER.
PORTFOLIO_UPDATES ?= 400
PORTFOLIO_TURNOVER ?= 0
# Risk-adjusted reward (differential Sharpe) so diversification's variance
# reduction scores; raw "excess_return" pins the agent to equal-weight.
PORTFOLIO_REWARD_MODE ?= differential_sharpe
# Cross-sector universe (one name per sector) with full 1962+ history — the most
# decorrelated set available while keeping the 1970s narrative. Bonds/gold ETFs
# (TLT/GLD) only start ~2002-2004, so they're excluded to preserve the story.
PORTFOLIO_TICKERS ?= IBM XOM JNJ KO GE MCD
train-portfolio:
	REDIS_URL=$(LOCAL_REDIS_URL) \
	TIMESCALE_URL=$(LOCAL_TIMESCALE_URL) \
	$(UV_RUN) python scripts/train_portfolio.py \
	    --tickers $(PORTFOLIO_TICKERS) --start $(LIFELONG_START) \
	    --end $(LIFELONG_END) --initial-capital $(LIFELONG_CAPITAL) \
	    --observation-lag-steps $(LIFELONG_LAG) \
	    --encoder-device $(LIFELONG_ENCODER_DEVICE) \
	    --reward-mode $(PORTFOLIO_REWARD_MODE) \
	    --updates $(PORTFOLIO_UPDATES) --turnover-penalty $(PORTFOLIO_TURNOVER) \
	    $(ARGS)

# Behavioural simulation suite for the article: rebalancing signature, crisis
# stress tests, input-sensitivity probe and universe generalization.
experiments-portfolio:
	REDIS_URL=$(LOCAL_REDIS_URL) \
	TIMESCALE_URL=$(LOCAL_TIMESCALE_URL) \
	$(UV_RUN) python scripts/run_portfolio_experiments.py \
	    --tickers $(PORTFOLIO_TICKERS) --start $(LIFELONG_START) \
	    --end $(LIFELONG_END) --encoder-device $(LIFELONG_ENCODER_DEVICE) \
	    $(ARGS)

# One-shot inference: today's target allocation for the universe (serving path).
infer-portfolio:
	REDIS_URL=$(LOCAL_REDIS_URL) \
	TIMESCALE_URL=$(LOCAL_TIMESCALE_URL) \
	$(UV_RUN) python scripts/infer_portfolio.py \
	    --start $(LIFELONG_START) --end $(LIFELONG_END) \
	    --encoder-device $(LIFELONG_ENCODER_DEVICE) \
	    $(ARGS)

# Narrate one trained portfolio life: $100 over the decades across the universe,
# agent vs equal-weight, realised Sharpe, and how it actually allocated.
run-portfolio:
	REDIS_URL=$(LOCAL_REDIS_URL) \
	TIMESCALE_URL=$(LOCAL_TIMESCALE_URL) \
	$(UV_RUN) python scripts/run_portfolio_sim.py \
	    --tickers $(PORTFOLIO_TICKERS) --start $(LIFELONG_START) \
	    --end $(LIFELONG_END) --initial-capital $(LIFELONG_CAPITAL) \
	    --observation-lag-steps $(LIFELONG_LAG) \
	    --encoder-device $(LIFELONG_ENCODER_DEVICE) \
	    $(ARGS)
