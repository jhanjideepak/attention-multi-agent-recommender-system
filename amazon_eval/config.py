"""
Amazon Video Games evaluation config.

Independent of MovieLens paths in root config.py.
Does not modify AMARS agents or external baseline model code.
"""

from pathlib import Path

from config import (
    K,
    RANDOM_SEED,
    RELEVANCE_THRESHOLD,
    FUSION_BLEND_MODE,
    MIN_USER_RATINGS,
    MIN_ITEM_RATINGS,
    GATE_RUN_NAME,
    GEORGE_P2,
)

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent

# Raw Amazon files (JSON-lines)
REVIEWS_FILE = Path("/Users/deepakjhanji/Downloads/Video_Games.json")
META_FILE = Path("/Users/deepakjhanji/Downloads/meta_Video_Games.json")

# Dedicated outputs — never overwrite MovieLens thesis / external results
OUTPUT_DIR = REPO_ROOT / "outputs" / "amazon_videogames"
AMARS_OUTPUT_DIR = OUTPUT_DIR / ("amars" if not GATE_RUN_NAME else f"amars_{GATE_RUN_NAME}")
if GEORGE_P2:
    AMARS_OUTPUT_DIR = AMARS_OUTPUT_DIR / "george_p2"
EXTERNAL_OUTPUT_DIR = OUTPUT_DIR / "external_baselines"

# Light category CB: multi-hot over category tokens + brand
INCLUDE_BRAND = True
MAX_CATEGORY_FEATURES = 5000  # cap rare tokens if vocabulary explodes
MIN_FEATURE_COUNT = 5         # drop features seen on fewer than N items

# Same relevance rule as MovieLens (Amazon stars are also 1–5)
IMPLICIT_THRESHOLD = RELEVANCE_THRESHOLD
N_BOOTSTRAP = 1000
