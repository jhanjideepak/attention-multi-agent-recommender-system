"""
utils/preprocessor.py
──────────────────────
All data cleaning, encoding, bias computation, and train/val/test splitting.
Outputs aligned DataFrames and index maps consumed by every agent.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from config import (
    MIN_USER_RATINGS, MIN_ITEM_RATINGS,
    TRAIN_RATIO, VAL_RATIO, RANDOM_SEED,
)


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Filter sparse users and items
# ─────────────────────────────────────────────────────────────────────────────

def filter_ratings(ratings: pd.DataFrame,
                   min_user: int = MIN_USER_RATINGS,
                   min_item: int = MIN_ITEM_RATINGS) -> pd.DataFrame:
    """
    Iteratively remove users with < min_user ratings and
    items with < min_item ratings until stable.
    """
    prev_len = len(ratings) + 1
    while len(ratings) < prev_len:
        prev_len = len(ratings)
        user_counts = ratings["userId"].value_counts()
        ratings = ratings[ratings["userId"].isin(
            user_counts[user_counts >= min_user].index)]
        item_counts = ratings["movieId"].value_counts()
        ratings = ratings[ratings["movieId"].isin(
            item_counts[item_counts >= min_item].index)]
    print(f"After filtering: {len(ratings):,} ratings | "
          f"{ratings['userId'].nunique():,} users | "
          f"{ratings['movieId'].nunique():,} movies")
    return ratings.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Encode user and item IDs to contiguous integers
# ─────────────────────────────────────────────────────────────────────────────

def encode_ids(ratings: pd.DataFrame):
    """
    Map userId and movieId to contiguous zero-based integer indices.

    Returns
    -------
    ratings      : DataFrame with added columns user_idx, item_idx
    user_encoder : fitted LabelEncoder for userId
    item_encoder : fitted LabelEncoder for movieId
    user_index   : dict {userId -> user_idx}
    item_index   : dict {movieId -> item_idx}
    """
    user_enc = LabelEncoder().fit(ratings["userId"])
    item_enc = LabelEncoder().fit(ratings["movieId"])

    ratings = ratings.copy()
    ratings["user_idx"] = user_enc.transform(ratings["userId"])
    ratings["item_idx"] = item_enc.transform(ratings["movieId"])

    user_index = {uid: idx for idx, uid in enumerate(user_enc.classes_)}
    item_index = {mid: idx for idx, mid in enumerate(item_enc.classes_)}

    return ratings, user_enc, item_enc, user_index, item_index


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Compute global mean, user bias, item bias
# ─────────────────────────────────────────────────────────────────────────────

def compute_biases(ratings: pd.DataFrame):
    """
    Compute global mean mu, per-user bias b_u, per-item bias b_i.
    These are used in SVD centring: r_centred = r - mu - b_u - b_i

    Returns
    -------
    mu       : float
    user_bias: dict {user_idx -> float}
    item_bias: dict {item_idx -> float}
    """
    mu = ratings["rating"].mean()

    # User bias: mean(r - mu) per user
    df = ratings.copy()
    df["r_mu"] = df["rating"] - mu
    user_bias = df.groupby("user_idx")["r_mu"].mean().to_dict()

    # Item bias: mean(r - mu - b_u) per item
    df["b_u"] = df["user_idx"].map(user_bias)
    df["r_mu_bu"] = df["r_mu"] - df["b_u"]
    item_bias = df.groupby("item_idx")["r_mu_bu"].mean().to_dict()

    return mu, user_bias, item_bias


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Temporal train / val / test split (per user, chronological)
# ─────────────────────────────────────────────────────────────────────────────

def temporal_split(ratings: pd.DataFrame,
                   train_ratio: float = TRAIN_RATIO,
                   val_ratio: float = VAL_RATIO):
    """
    Sort each user's ratings by timestamp and split chronologically.
    80% train | 10% val | 10% test  (proportions configurable).

    Returns
    -------
    train_df, val_df, test_df : DataFrames
    """
    ratings = ratings.sort_values(["user_idx", "timestamp"]).reset_index(drop=True)

    train_rows, val_rows, test_rows = [], [], []

    for _, group in ratings.groupby("user_idx"):
        n = len(group)
        n_train = max(1, int(n * train_ratio))
        n_val   = max(1, int(n * val_ratio))

        train_rows.append(group.iloc[:n_train])
        val_rows.append(group.iloc[n_train:n_train + n_val])
        test_rows.append(group.iloc[n_train + n_val:])

    train_df = pd.concat(train_rows).reset_index(drop=True)
    val_df   = pd.concat(val_rows).reset_index(drop=True)
    test_df  = pd.concat(test_rows).reset_index(drop=True)

    print(f"Split  →  train: {len(train_df):,} | "
          f"val: {len(val_df):,} | test: {len(test_df):,}")
    return train_df, val_df, test_df


# ─────────────────────────────────────────────────────────────────────────────
# Step 5: Build genre vectors for movies (for Trending Agent genre filter)
# ─────────────────────────────────────────────────────────────────────────────

def build_genre_vectors(movies: pd.DataFrame,
                         item_index: dict) -> np.ndarray:
    """
    One-hot encode pipe-separated genre strings into a (n_items x n_genres) matrix.

    Returns
    -------
    genre_matrix : np.ndarray shape (n_items, n_genres), L2-normalised
    genre_names  : list of genre label strings
    """
    all_genres = set()
    for genres_str in movies["genres"]:
        for g in genres_str.split("|"):
            all_genres.add(g)
    genre_names = sorted(all_genres - {"(no genres listed)"})
    genre_to_idx = {g: i for i, g in enumerate(genre_names)}

    n_items  = len(item_index)
    n_genres = len(genre_names)
    G = np.zeros((n_items, n_genres), dtype=np.float32)

    for _, row in movies.iterrows():
        mid = row["movieId"]
        if mid not in item_index:
            continue
        idx = item_index[mid]
        for genre in row["genres"].split("|"):
            if genre in genre_to_idx:
                G[idx, genre_to_idx[genre]] = 1.0

    # L2 normalise
    norms = np.linalg.norm(G, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    G = G / norms

    return G, genre_names


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: run full pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(ratings_raw: pd.DataFrame, movies_raw: pd.DataFrame):
    """
    Run all preprocessing steps in order and return a single bundle dict.
    """
    print("=== Preprocessing pipeline ===")
    ratings = filter_ratings(ratings_raw)
    ratings, user_enc, item_enc, user_index, item_index = encode_ids(ratings)
    mu, user_bias, item_bias = compute_biases(ratings)
    train_df, val_df, test_df = temporal_split(ratings)
    genre_matrix, genre_names = build_genre_vectors(movies_raw, item_index)

    return {
        "ratings":      ratings,
        "train":        train_df,
        "val":          val_df,
        "test":         test_df,
        "user_index":   user_index,
        "item_index":   item_index,
        "user_enc":     user_enc,
        "item_enc":     item_enc,
        "mu":           mu,
        "user_bias":    user_bias,
        "item_bias":    item_bias,
        "genre_matrix": genre_matrix,
        "genre_names":  genre_names,
        "n_users":      len(user_index),
        "n_items":      len(item_index),
    }
