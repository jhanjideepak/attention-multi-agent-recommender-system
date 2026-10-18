"""Shared Amazon preprocess + light category CB matrix."""

from __future__ import annotations

from utils.preprocessor import run_pipeline

from amazon_eval.category_features import build_category_matrix
from amazon_eval.loader import load_amazon_bundle


def prepare_amazon():
    """
    Returns
    -------
    bundle : preprocessor bundle (train/val/test, biases, genre_matrix, …)
    category_matrix : np.ndarray used as CB / LightFM content features
    feature_names : list[str]
    """
    raw = load_amazon_bundle()
    bundle = run_pipeline(raw["ratings"], raw["movies"])
    category_matrix, feature_names = build_category_matrix(
        raw["movies"], bundle["item_index"]
    )
    return bundle, category_matrix, feature_names
