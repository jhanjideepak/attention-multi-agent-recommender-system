"""
agents/cb_agent.py
───────────────────
Content-Based Agent — MovieLens Tag Genome.

Each movie is a 1,100-dimensional relevance vector (pre-computed, L2-normalised).
A user profile is the rating-weighted average of genome vectors for rated movies.
Recommendation scores are cosine similarities between user profile and item vectors.

Because the genome matrix is already L2-normalised in data_loader.build_genome_matrix(),
cosine similarity reduces to a dot product, making batch scoring a single matrix multiply.
"""

import numpy as np
from config import RANDOM_SEED


class CBAgent:
    """Tag Genome content-based filtering agent."""

    def __init__(self):
        self.genome_matrix   = None   # (n_items, n_tags) L2-normalised
        self.user_profiles   = {}     # {user_idx -> (n_tags,) profile vector}
        self.is_fitted       = False

    # ──────────────────────────────────────────────────────────
    # Training (profile construction)
    # ──────────────────────────────────────────────────────────

    def fit(self, train_df, genome_matrix: np.ndarray, mu: float):
        """
        Build user content profiles from the training ratings.

        Profile for user u:
            P_u = Σ_i [ max(r_ui - mu, 0.1) * G_i ] / Σ_i [ max(r_ui - mu, 0.1) ]

        Parameters
        ----------
        train_df      : DataFrame  user_idx, item_idx, rating
        genome_matrix : np.ndarray (n_items, n_tags) L2-normalised
        mu            : float  global mean rating (for centring weights)
        """
        self.genome_matrix = genome_matrix
        self.mu            = mu
        self.n_items       = genome_matrix.shape[0]
        self.n_tags        = genome_matrix.shape[1]

        print(f"Building CB user profiles "
              f"(genome: {genome_matrix.shape[0]} × {genome_matrix.shape[1]}) ...")

        for user_idx, group in train_df.groupby("user_idx"):
            weights   = np.maximum(group["rating"].values - mu, 0.1).astype(np.float32)
            item_idxs = group["item_idx"].values

            # Only use items that exist in the genome matrix
            valid = item_idxs < self.n_items
            if not valid.any():
                continue
            item_idxs = item_idxs[valid]
            weights   = weights[valid]

            weighted_sum = (weights[:, None] * genome_matrix[item_idxs]).sum(axis=0)
            profile      = weighted_sum / (weights.sum() + 1e-8)

            # L2-normalise the profile so scores stay in [-1, 1]
            norm = np.linalg.norm(profile)
            if norm > 0:
                profile = profile / norm

            self.user_profiles[user_idx] = profile.astype(np.float32)

        self.is_fitted = True
        print(f"CB Agent fitted: {len(self.user_profiles)} user profiles built.")

    # ──────────────────────────────────────────────────────────
    # Inference
    # ──────────────────────────────────────────────────────────

    def predict(self, user_idx: int, item_indices: np.ndarray = None) -> np.ndarray:
        """
        Return cosine similarity scores between user profile and items.

        Returns
        -------
        np.ndarray shape (n_items or len(item_indices),)
        """
        assert self.is_fitted, "Call fit() before predict()"
        if item_indices is None:
            item_indices = np.arange(self.n_items)

        profile = self.user_profiles.get(user_idx)
        if profile is None:
            # Cold-start fallback: uniform zero scores
            return np.zeros(len(item_indices), dtype=np.float32)

        # Cosine similarity = dot product (both sides L2-normalised)
        scores = self.genome_matrix[item_indices] @ profile
        return scores.astype(np.float32)

    def top_k(self, user_idx: int, k: int,
              exclude_seen: set = None) -> np.ndarray:
        scores = self.predict(user_idx)
        if exclude_seen:
            scores[list(exclude_seen)] = -np.inf
        return np.argsort(scores)[::-1][:k]

    # ──────────────────────────────────────────────────────────
    # Features for Fusion Agent
    # ──────────────────────────────────────────────────────────

    def confidence(self, user_idx: int) -> float:
        """L2 norm of user content profile (0 for cold-start users)."""
        profile = self.user_profiles.get(user_idx)
        if profile is None:
            return 0.0
        return float(np.linalg.norm(profile))

    def top_tags(self, user_idx: int, n: int = 3,
                 tag_labels: list = None) -> list:
        """
        Return the n highest-relevance tag names for a user profile.
        Used by the Explanation Agent.

        Parameters
        ----------
        tag_labels : list of str, length n_tags (genome-tags tag descriptions)
        """
        profile = self.user_profiles.get(user_idx)
        if profile is None or tag_labels is None:
            return []
        top_idx = np.argsort(profile)[::-1][:n]
        return [tag_labels[i] for i in top_idx]

    def top_item_tags(self, item_idx: int, n: int = 3,
                      tag_labels: list = None) -> list:
        """Return the top-n tags for a specific item (from genome matrix)."""
        if tag_labels is None or item_idx >= self.n_items:
            return []
        tag_scores = self.genome_matrix[item_idx]
        top_idx    = np.argsort(tag_scores)[::-1][:n]
        return [tag_labels[i] for i in top_idx]
