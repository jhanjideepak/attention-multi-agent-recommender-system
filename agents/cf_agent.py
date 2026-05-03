"""
agents/cf_agent.py
───────────────────
Collaborative Filtering Agent — SVD-based matrix factorisation.

Model:  r_hat(u, i) = mu + b_u + b_i + U_u · V_i

The truncated SVD decomposes the centred, bias-adjusted sparse rating matrix
into k=50 latent factors using scipy.sparse.linalg.svds (CPU-friendly).

The CF Agent's confidence for a given user is the L2 norm of that user's
latent factor vector U_u, passed as a feature to the Attention Fusion Agent.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from config import SVD_FACTORS, RANDOM_SEED


class CFAgent:
    """SVD-based Collaborative Filtering Agent."""

    def __init__(self, n_factors: int = SVD_FACTORS):
        self.n_factors  = n_factors
        self.U          = None   # (n_users, k) user latent factors
        self.V          = None   # (n_items, k) item latent factors
        self.mu         = None   # global mean
        self.user_bias  = None   # (n_users,) user bias vector
        self.item_bias  = None   # (n_items,) item bias vector
        self.is_fitted  = False

    # ──────────────────────────────────────────────────────────
    # Training
    # ──────────────────────────────────────────────────────────

    def fit(self, train_df, n_users: int, n_items: int,
            mu: float, user_bias: dict, item_bias: dict):
        """
        Build the centred sparse rating matrix and run truncated SVD.

        Parameters
        ----------
        train_df   : DataFrame with columns user_idx, item_idx, rating
        n_users    : int  total number of users (after filtering/encoding)
        n_items    : int  total number of items
        mu         : float  global mean rating
        user_bias  : dict  {user_idx -> float}
        item_bias  : dict  {item_idx -> float}
        """
        self.mu         = mu
        self.n_users    = n_users
        self.n_items    = n_items

        # Store bias as arrays for fast indexing
        self.user_bias_arr = np.array(
            [user_bias.get(u, 0.0) for u in range(n_users)], dtype=np.float32)
        self.item_bias_arr = np.array(
            [item_bias.get(i, 0.0) for i in range(n_items)], dtype=np.float32)

        print(f"Building sparse rating matrix ({n_users} × {n_items}) ...")
        rows = train_df["user_idx"].values
        cols = train_df["item_idx"].values

        # Centre ratings: r_centred = r - mu - b_u - b_i
        centred = (train_df["rating"].values.astype(np.float32)
                   - mu
                   - self.user_bias_arr[rows]
                   - self.item_bias_arr[cols])

        R = sp.csr_matrix((centred, (rows, cols)),
                          shape=(n_users, n_items), dtype=np.float32)

        print(f"Running truncated SVD (k={self.n_factors}) ...")
        U, sigma, Vt = svds(R.astype(np.float64), k=self.n_factors)

        # Sort singular values descending
        order       = np.argsort(sigma)[::-1]
        sigma       = sigma[order]
        U           = U[:, order]
        Vt          = Vt[order, :]

        # Absorb square-root of sigma into both factors
        sqrt_sigma  = np.sqrt(sigma)
        self.U      = (U * sqrt_sigma).astype(np.float32)   # (n_users, k)
        self.V      = (Vt.T * sqrt_sigma).astype(np.float32) # (n_items, k)
        self.is_fitted = True
        print("CF Agent fitted.")

    # ──────────────────────────────────────────────────────────
    # Inference
    # ──────────────────────────────────────────────────────────

    def predict(self, user_idx: int, item_indices: np.ndarray = None) -> np.ndarray:
        """
        Predict ratings for a user across all (or specified) items.

        Returns
        -------
        np.ndarray shape (n_items,)  predicted ratings
        """
        assert self.is_fitted, "Call fit() before predict()"
        if item_indices is None:
            item_indices = np.arange(self.n_items)

        scores = (self.mu
                  + self.user_bias_arr[user_idx]
                  + self.item_bias_arr[item_indices]
                  + self.U[user_idx] @ self.V[item_indices].T)
        return scores.astype(np.float32)

    def top_k(self, user_idx: int, k: int,
              exclude_seen: set = None) -> np.ndarray:
        """
        Return top-k item indices (excluding already-seen items).
        """
        scores = self.predict(user_idx)
        if exclude_seen:
            scores[list(exclude_seen)] = -np.inf
        return np.argsort(scores)[::-1][:k]

    # ──────────────────────────────────────────────────────────
    # Features for Fusion Agent
    # ──────────────────────────────────────────────────────────

    def confidence(self, user_idx: int) -> float:
        """L2 norm of user's latent vector — proxy for CF reliability."""
        return float(np.linalg.norm(self.U[user_idx]))
