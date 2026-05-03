"""
agents/temporal_agent.py
─────────────────────────
Temporal Agent — exponential decay weighting over rating history.

Addresses the core limitation of standard CF: all historical ratings are
treated equally regardless of age. User tastes drift over time; this agent
down-weights old ratings and up-weights recent ones before recomputing
the SVD-based prediction.

Decay formula:
    w(t) = exp(-lambda * days_since_rating / 365)

where lambda=0.5 gives a half-life of approximately 1.4 years.

Drift detection:
    Compare cosine similarity between the all-time user latent vector and
    a latent vector constructed only from the last RECENCY_DAYS ratings.
    Low similarity → high taste drift → Fusion Agent assigns higher temporal weight.
"""

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
import scipy.sparse as sp

from config import SVD_FACTORS, DECAY_LAMBDA, RECENCY_DAYS, RANDOM_SEED


class TemporalAgent:
    """Recency-weighted SVD recommendation agent."""

    def __init__(self, decay_lambda: float = DECAY_LAMBDA,
                 recency_days: int = RECENCY_DAYS,
                 n_factors: int = SVD_FACTORS):
        self.decay_lambda  = decay_lambda
        self.recency_days  = recency_days
        self.n_factors     = n_factors
        self.is_fitted     = False

    # ──────────────────────────────────────────────────────────
    # Training
    # ──────────────────────────────────────────────────────────

    def fit(self, train_df: pd.DataFrame, n_users: int, n_items: int,
            mu: float, user_bias: dict, item_bias: dict):
        """
        Build a recency-weighted sparse rating matrix and run truncated SVD.
        The decay weights replace uniform weights in the centring step.
        """
        self.mu      = mu
        self.n_users = n_users
        self.n_items = n_items

        self.user_bias_arr = np.array(
            [user_bias.get(u, 0.0) for u in range(n_users)], dtype=np.float32)
        self.item_bias_arr = np.array(
            [item_bias.get(i, 0.0) for i in range(n_items)], dtype=np.float32)

        # Infer reference time (latest timestamp in training set)
        self.ref_timestamp = int(train_df["timestamp"].max())

        rows    = train_df["user_idx"].values
        cols    = train_df["item_idx"].values
        ratings = train_df["rating"].values.astype(np.float32)
        ts      = train_df["timestamp"].values

        decay_weights = self._compute_decay(ts)

        centred = (ratings
                   - mu
                   - self.user_bias_arr[rows]
                   - self.item_bias_arr[cols]) * decay_weights

        R = sp.csr_matrix((centred, (rows, cols)),
                          shape=(n_users, n_items), dtype=np.float64)

        print(f"Running temporal SVD (k={self.n_factors}) ...")
        U, sigma, Vt = svds(R, k=self.n_factors)
        order        = np.argsort(sigma)[::-1]
        sigma, U, Vt = sigma[order], U[:, order], Vt[order, :]
        sqrt_sigma   = np.sqrt(sigma)

        self.U = (U * sqrt_sigma).astype(np.float32)
        self.V = (Vt.T * sqrt_sigma).astype(np.float32)

        # Build per-user recency score (proportion of ratings in last RECENCY_DAYS)
        self._build_recency_scores(train_df)
        # Detect drift: cosine sim between all-time vs recent user vector
        self._build_drift_scores(train_df)

        self.is_fitted = True
        print("Temporal Agent fitted.")

    def _compute_decay(self, timestamps: np.ndarray) -> np.ndarray:
        days = (self.ref_timestamp - timestamps) / 86400.0  # seconds → days
        return np.exp(-self.decay_lambda * days / 365.0).astype(np.float32)

    def _build_recency_scores(self, train_df: pd.DataFrame):
        """Proportion of each user's ratings within the last RECENCY_DAYS."""
        cutoff = self.ref_timestamp - self.recency_days * 86400
        self.recency_score = {}
        for u, group in train_df.groupby("user_idx"):
            recent = (group["timestamp"] >= cutoff).sum()
            self.recency_score[u] = recent / max(len(group), 1)

    def _build_drift_scores(self, train_df: pd.DataFrame):
        """
        Per-user taste drift score: 1 - cosine_similarity(all_time_vec, recent_vec).
        Higher score = more drift = Temporal Agent should receive more weight.
        """
        cutoff      = self.ref_timestamp - self.recency_days * 86400
        self.drift  = {}

        for u in range(self.n_users):
            u_vec = self.U[u]
            recent_rows = train_df[(train_df["user_idx"] == u) &
                                   (train_df["timestamp"] >= cutoff)]
            if len(recent_rows) < 2:
                self.drift[u] = 0.0
                continue

            # Build mini recent vector: mean of V rows for recently rated items
            recent_V = self.V[recent_rows["item_idx"].values].mean(axis=0)
            norm_u   = np.linalg.norm(u_vec)
            norm_r   = np.linalg.norm(recent_V)
            if norm_u < 1e-8 or norm_r < 1e-8:
                self.drift[u] = 0.0
                continue
            cos_sim       = float(np.dot(u_vec, recent_V) / (norm_u * norm_r))
            self.drift[u] = max(0.0, 1.0 - cos_sim)

    # ──────────────────────────────────────────────────────────
    # Inference
    # ──────────────────────────────────────────────────────────

    def predict(self, user_idx: int, item_indices: np.ndarray = None) -> np.ndarray:
        assert self.is_fitted
        if item_indices is None:
            item_indices = np.arange(self.n_items)
        scores = (self.mu
                  + self.user_bias_arr[user_idx]
                  + self.item_bias_arr[item_indices]
                  + self.U[user_idx] @ self.V[item_indices].T)
        return scores.astype(np.float32)

    def top_k(self, user_idx: int, k: int, exclude_seen: set = None):
        scores = self.predict(user_idx)
        if exclude_seen:
            scores[list(exclude_seen)] = -np.inf
        return np.argsort(scores)[::-1][:k]

    # ──────────────────────────────────────────────────────────
    # Features for Fusion Agent
    # ──────────────────────────────────────────────────────────

    def get_recency_score(self, user_idx: int) -> float:
        return self.recency_score.get(user_idx, 0.0)

    def get_drift_score(self, user_idx: int) -> float:
        """Higher drift → Temporal Agent deserves more attention weight."""
        return self.drift.get(user_idx, 0.0)
