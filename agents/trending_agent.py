"""
agents/trending_agent.py
─────────────────────────
Trending Agent — short-term popularity momentum.

Captures a signal entirely absent from both CF (long-term preferences) and
CB (static item content): a movie suddenly gaining rating activity.

Trending score for item i:
    trend(i) = ratings_last_W_days(i) / (avg_ratings_per_W_days(i) + epsilon)

score > 1.0  →  above average activity
score > 2.0  →  strong momentum

Personalisation:
    Trending scores are filtered by genre affinity — only items whose genre
    vector has cosine similarity > GENRE_SIM_THRESHOLD with the user's genre
    preference profile are eligible. This prevents the agent from just
    surfacing globally popular items regardless of user taste.

The Fusion Agent assigns higher weight to this agent for users with sparse
long-term histories, for whom trending signals compensate for thin CF signal.
"""

import numpy as np
import pandas as pd
from config import WINDOW_DAYS, TREND_EPSILON, GENRE_SIM_THRESHOLD


class TrendingAgent:
    """Rolling-window popularity momentum agent with genre affinity filtering."""

    def __init__(self,
                 window_days: int = WINDOW_DAYS,
                 epsilon: float = TREND_EPSILON,
                 genre_threshold: float = GENRE_SIM_THRESHOLD):
        self.window_days     = window_days
        self.epsilon         = epsilon
        self.genre_threshold = genre_threshold
        self.is_fitted       = False

    # ──────────────────────────────────────────────────────────
    # Training
    # ──────────────────────────────────────────────────────────

    def fit(self, train_df: pd.DataFrame, n_items: int,
            genre_matrix: np.ndarray):
        """
        Compute per-item trending scores from the training timestamps.

        Parameters
        ----------
        train_df      : DataFrame  user_idx, item_idx, rating, timestamp
        n_items       : int
        genre_matrix  : np.ndarray (n_items, n_genres) L2-normalised
        """
        self.n_items      = n_items
        self.genre_matrix = genre_matrix

        ref_ts  = int(train_df["timestamp"].max())
        cutoff  = ref_ts - self.window_days * 86400

        # Total rating count per item per window period (for historical average)
        # Approximate: use full dataset length to estimate number of windows
        total_seconds  = ref_ts - int(train_df["timestamp"].min()) + 1
        n_windows      = max(total_seconds / (self.window_days * 86400), 1.0)

        item_total_counts = (train_df.groupby("item_idx")["rating"]
                             .count().reindex(range(n_items), fill_value=0))
        avg_per_window    = item_total_counts.values / n_windows

        # Recent counts: ratings in the last window
        recent_df     = train_df[train_df["timestamp"] >= cutoff]
        recent_counts = (recent_df.groupby("item_idx")["rating"]
                         .count().reindex(range(n_items), fill_value=0).values)

        self.trend_scores = (recent_counts /
                             (avg_per_window + self.epsilon)).astype(np.float32)

        print(f"Trending Agent fitted. "
              f"Max trend score: {self.trend_scores.max():.2f} | "
              f"Items with score > 1.0: "
              f"{(self.trend_scores > 1.0).sum():,}")

        # Build genre preference profiles per user
        self._build_user_genre_profiles(train_df)
        self.is_fitted = True

    def _build_user_genre_profiles(self, train_df: pd.DataFrame):
        """Rating-weighted average of genre vectors for each user."""
        self.user_genre_profiles = {}
        for u, group in train_df.groupby("user_idx"):
            item_idxs = group["item_idx"].values
            weights   = group["rating"].values.astype(np.float32)
            valid     = item_idxs < self.n_items
            if not valid.any():
                continue
            item_idxs = item_idxs[valid]
            weights   = weights[valid]
            profile   = (weights[:, None] * self.genre_matrix[item_idxs]).sum(axis=0)
            norm = np.linalg.norm(profile)
            if norm > 0:
                profile = profile / norm
            self.user_genre_profiles[u] = profile.astype(np.float32)

    # ──────────────────────────────────────────────────────────
    # Inference
    # ──────────────────────────────────────────────────────────

    def predict(self, user_idx: int, item_indices: np.ndarray = None) -> np.ndarray:
        """
        Return trending scores for items, zeroed out for genre-mismatched items.

        Returns
        -------
        np.ndarray  shape (n_items or len(item_indices),)
        """
        assert self.is_fitted
        if item_indices is None:
            item_indices = np.arange(self.n_items)

        scores = self.trend_scores[item_indices].copy()

        # Genre affinity filter
        user_profile = self.user_genre_profiles.get(user_idx)
        if user_profile is not None:
            genre_sims = self.genre_matrix[item_indices] @ user_profile
            mask       = genre_sims < self.genre_threshold
            scores[mask] = 0.0

        return scores

    def top_k(self, user_idx: int, k: int, exclude_seen: set = None):
        scores = self.predict(user_idx)
        if exclude_seen:
            scores[list(exclude_seen)] = -np.inf
        return np.argsort(scores)[::-1][:k]

    # ──────────────────────────────────────────────────────────
    # Features for Fusion Agent
    # ──────────────────────────────────────────────────────────

    def get_trend_score(self, item_idx: int) -> float:
        return float(self.trend_scores[item_idx]) if self.is_fitted else 0.0
