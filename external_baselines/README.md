# External baselines (NCF, LightFM, MultVAE)

Standalone recommenders for thesis comparison with AMARS.

**This package does not change** `evaluation/ablation.py`, `evaluation/thesis_baselines.py`, or any AMARS agents. Results go under `outputs/external_baselines/`.

## Why separate?

Yes — for a thesis it is better to:

1. Keep the existing AMARS ablation / RQ1 table frozen.
2. Train stronger external models in their own script with the **same** train/val/test split and metrics.
3. Write a comparison Markdown that can pull in `outputs/thesis_results_with_ci.csv` when present.

## Install

```bash
pip install -r external_baselines/requirements.txt
```

(`torch`, `lightfm` — not required for core AMARS.)

## Run

From the repo root:

```bash
# Full evaluation (slow on MovieLens 20M, especially NCF / MultVAE on CPU)
python -m external_baselines.evaluate

# Subset of models
python -m external_baselines.evaluate --models ncf lightfm

# Smoke test: fewer epochs, 2000 test users
python -m external_baselines.evaluate --quick

# Cap users without changing epochs
python -m external_baselines.evaluate --models lightfm --max-eval-users 5000
```

## Outputs

| File | Purpose |
|------|---------|
| `outputs/external_baselines/external_baseline_results.csv` | Metrics + bootstrap CIs |
| `outputs/external_baselines/external_baselines_vs_amars.md` | Report; merges AMARS CSV if available |

## Protocol notes

- Same preprocessing as AMARS (`utils.preprocessor.run_pipeline`).
- Same `K` and relevance threshold from root `config.py`.
- Training uses **implicit** positives (`rating ≥ RELEVANCE_THRESHOLD`).
- LightFM optionally uses Tag Genome item features (see `external_baselines/config.py`).

## Speedups (already wired)

- Torch models use **MPS** on Apple Silicon (else CUDA, else CPU).
- NCF / MultVAE / LightFM recommend via **batched** scoring (`recommend_many`), not a slow per-user Python loop.
- LightFM caches item latents and scores with dense matmuls.

Restart any in-flight `--quick` / full run after pulling these changes so they take effect.
