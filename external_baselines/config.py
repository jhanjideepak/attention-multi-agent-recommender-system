"""
Hyperparameters for external neural / hybrid baselines only.

AMARS config.py is imported for shared paths, K, seed, and relevance threshold.
Nothing in this package writes back into AMARS agents or ablation.
"""

from pathlib import Path

from config import (
    K,
    RANDOM_SEED,
    RELEVANCE_THRESHOLD,
)

# Package root and dedicated outputs (never overwrites thesis_evaluation_report.md)
PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
OUTPUT_DIR = REPO_ROOT / "outputs" / "external_baselines"

# Which models to run (override via CLI)
DEFAULT_MODELS = ("ncf", "lightfm", "multvae")

# Implicit feedback cutoff used by NCF / LightFM / MultVAE training
IMPLICIT_THRESHOLD = RELEVANCE_THRESHOLD  # ≥ 4.0 stars → positive

# Optional smoke-test: evaluate only the first N test users (None = all)
MAX_EVAL_USERS = None

# Bootstrap CIs (same spirit as thesis_baselines; independent run)
N_BOOTSTRAP = 1000

# ── NCF (NeuMF) ──────────────────────────────────────────────
NCF_EMBED_DIM = 32
NCF_MLP_LAYERS = (64, 32, 16)
NCF_EPOCHS = 5
NCF_BATCH_SIZE = 4096
NCF_NEG_RATIO = 4
NCF_LR = 1e-3
NCF_WEIGHT_DECAY = 1e-6
NCF_SCORE_USER_BATCH = 64     # users scored together at inference (MPS-friendly)
NCF_SCORE_ITEM_BATCH = 4096   # items per chunk inside a user batch

# ── LightFM ──────────────────────────────────────────────────
LIGHTFM_COMPONENTS = 64
LIGHTFM_LOSS = "warp"          # warp | bpr | logistic
LIGHTFM_EPOCHS = 20
LIGHTFM_LR = 0.05
LIGHTFM_ITEM_ALPHA = 1e-6
LIGHTFM_USER_ALPHA = 1e-6
LIGHTFM_USE_GENOME = True      # side features from Tag Genome when available
LIGHTFM_THREADS = 8
LIGHTFM_SCORE_USER_BATCH = 1024

# ── MultVAE ──────────────────────────────────────────────────
MULTVAE_HIDDEN = 600
MULTVAE_LATENT = 200
MULTVAE_EPOCHS = 50
MULTVAE_BATCH_SIZE = 512
MULTVAE_LR = 1e-3
MULTVAE_WEIGHT_DECAY = 0.0
MULTVAE_ANNEAL_CAP = 0.2
MULTVAE_TOTAL_ANNEAL_STEPS = 20000
MULTVAE_DROPOUT = 0.5
MULTVAE_SCORE_USER_BATCH = 256
