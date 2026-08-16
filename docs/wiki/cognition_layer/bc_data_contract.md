# Behavioural-Cloning Data Contract

??? note "Relevant source files"

    - [gh:backend/cognition/training/dataset/schema.py]
    - [gh:backend/cognition/training/dataset/oracle.py]
    - [gh:backend/cognition/training/dataset/builder.py]
    - [gh:backend/cognition/training/dataset/loader.py]
    - [gh:backend/cognition/training/dataset/evaluation.py]
    - [gh:backend/cognition/training/dataset/registry.py]
    - [gh:backend/cognition/training/behavioral_cloning.py]
    - [gh:scripts/build_bc_dataset.py]
    - [gh:scripts/train_bc.py]

The BC dataset platform is the single, versioned source of Behavioural-Cloning
training data. It exists to make BC data **trustworthy and reproducible over
time**: every sample carries provenance, every dataset is tied to the encoder
weights that produced it, and evaluation measures *generalisation* (to unseen
tickers and future time) rather than in-distribution fit.

## Why it replaced the old flow

The previous pipeline (`merge_bc_datasets.py` + per-run `bc_dataset.npz`) had
three structural problems, all fixed here:

- **Dropped provenance.** Only `states/actions/weights` were saved; ticker and
  timestamp — which exist upstream — were discarded, so an "unseen ticker"
  estimate was impossible.
- **Mixed state spaces.** The merge zero-padded and concatenated a 224-d arena
  super-state with the 260-d agent state — different encoders, one file.
- **No reproducibility.** Nothing linked a trained policy to the dataset, the
  encoder weights, the git commit, or the seed.

`merge_bc_datasets.py` and `train_from_feedback.py` have been removed; use
`scripts/build_bc_dataset.py` and `scripts/train_bc.py` instead.

## The contract

A dataset is **one Parquet file + a sidecar `*.manifest.json`**.

| Column | Type | Meaning |
| --- | --- | --- |
| `state` | `Array(Float32, 260)` | 256-d Nexus `market_state` + 4 portfolio channels (the agent's serving input) |
| `action` | `Array(Float32, 4)` | oracle label: `direction, urgency, sizing, stop` |
| `weight` | `Float32` | per-sample loss weight |
| `ticker` | `Utf8` | provenance — enables leave-tickers-out splits |
| `timestamp` | `Datetime` | provenance — enables walk-forward splits |
| `regime` | `Int8` | coarse volatility regime `{0 calm, 1 normal, 2 stressed}` |
| `episode_id`, `step` | `Int32` | sample origin |

The manifest (`DatasetManifest`) records `schema_version`, `git_commit`, the
**`encoder_fingerprint`** (hash of the TFT+Nexus weights that produced the
states), the `oracle` spec, `tickers`, `seed`, and the Parquet `dataset_sha256`.
The loader refuses to pair a dataset with encoders whose fingerprint differs —
a retrained encoder invalidates the dataset *by design*.

## Source of truth

Data comes **only** from real-mode per-ticker historical episodes
(`HistoricalEpisodeGenerator`), labelled by a deterministic oracle
(`oracle.py`; default fractional-Kelly MA-crossover). This guarantees a single
canonical state space and genuine per-ticker provenance.

## Splits & evaluation

The loader produces **leak-checked** splits:

- `leave_tickers_out(...)` — hold out *entire tickers* (the unseen-ticker test).
- `walk_forward(...)` — hold out a *future time slice* (temporal generalisation).

`evaluation.py` reports per-dimension and per-ticker sign accuracy against an
always-flat baseline, and `acceptance_gate(...)` turns it into a pass/fail:
held-out **direction** accuracy must beat the flat baseline by a margin, and the
train→holdout gap must stay below a threshold (overfit guard).

Regularisation lives in `BCRegularizationConfig` (dropout, input jitter, entropy
bonus, weight decay); these default **off** to preserve the historical contract
and are opt-in via `scripts/train_bc.py` flags.

!!! warning "Input normalisation"
    Standardising inputs is **off by default**. The agent's serving path feeds
    raw 260-d states, so baking normalisation into BC training would diverge
    from serving unless the stats are folded into the model (future work).

## Workflow

```bash
# 1. Build a versioned dataset from real episodes (needs TimescaleDB + encoders)
make build-bc-dataset ARGS="--n-episodes 800 --held-out-tickers AAPL MSFT"

# 2. Train + evaluate on a leave-tickers-out hold-out (saves + registers)
make train-bc ARGS="--dropout --jitter 0.05 --entropy 0.01"

# 3. Leave-tickers-out CV generalisation gate (CI; non-zero exit on failure)
make bc-cv
```

Each trained policy is recorded in `models/registry.json` (and mirrored as
MLflow tags) with the dataset hash, encoder fingerprint, git commit, seed,
split, and held-out metrics — so any result can be traced back to the exact
inputs that produced it.

## Curriculum integration

`train_full_curriculum` consumes a `.parquet` dataset directly for Phase-A BC,
and accepts `held_out_tickers` so real-mode training excludes them while the
Sharpe phase scores its out-of-sample performance **only** on those unseen
tickers — a true generalisation signal for the shipped policy.
