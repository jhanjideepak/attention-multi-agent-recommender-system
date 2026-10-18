"""
Light category content features for Amazon Video Games.

Builds an L2-normalised multi-hot matrix (n_items × n_features) that can be
passed into CBAgent / LightFM in place of the MovieLens Tag Genome —
without modifying those classes.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from amazon_eval.config import INCLUDE_BRAND, MAX_CATEGORY_FEATURES, MIN_FEATURE_COUNT


def _item_tokens(row) -> list[str]:
    tokens = []
    genres = row.get("genres", "") or ""
    if genres and genres != "(no genres listed)":
        for g in str(genres).split("|"):
            g = g.strip()
            if g:
                tokens.append(f"cat:{g}")
    if INCLUDE_BRAND:
        brand = (row.get("brand") or "").strip()
        if brand:
            tokens.append(f"brand:{brand}")
    return tokens


def build_category_matrix(
    movies: pd.DataFrame,
    item_index: dict,
    min_feature_count: int = MIN_FEATURE_COUNT,
    max_features: int = MAX_CATEGORY_FEATURES,
) -> tuple[np.ndarray, list[str]]:
    """
    Parameters
    ----------
    movies      : DataFrame with movieId, genres, brand
    item_index  : {movieId -> item_idx} from preprocessor

    Returns
    -------
    matrix      : float32 (n_items, n_features), L2-normalised rows
    feature_names : list[str]
    """
    n_items = len(item_index)
    # Count feature frequency over catalogue items present in item_index
    counts: Counter = Counter()
    item_feats: dict[int, list[str]] = {}

    for _, row in movies.iterrows():
        mid = row["movieId"]
        if mid not in item_index:
            continue
        idx = item_index[mid]
        toks = _item_tokens(row)
        item_feats[idx] = toks
        counts.update(set(toks))  # count once per item

    # Keep frequent features, then cap vocabulary size
    kept = [f for f, c in counts.items() if c >= min_feature_count]
    kept.sort(key=lambda f: (-counts[f], f))
    if len(kept) > max_features:
        kept = kept[:max_features]
    feat_index = {f: i for i, f in enumerate(kept)}
    n_feats = len(kept)

    print(
        f"Building light category CB matrix "
        f"({n_items} items × {n_feats} features; "
        f"min_count={min_feature_count}, brand={INCLUDE_BRAND}) ..."
    )

    G = np.zeros((n_items, n_feats), dtype=np.float32)
    for idx, toks in item_feats.items():
        for t in toks:
            j = feat_index.get(t)
            if j is not None:
                G[idx, j] = 1.0

    norms = np.linalg.norm(G, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    G = G / norms

    covered = int((G.sum(axis=1) > 0).sum())
    print(f"  Category matrix built: {G.shape} | items with ≥1 feature: {covered:,}")
    return G, kept
