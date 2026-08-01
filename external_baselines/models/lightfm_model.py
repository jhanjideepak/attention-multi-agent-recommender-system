"""
LightFM hybrid / collaborative baseline (Kula, 2015).

Uses WARP (default) on implicit positives. Optionally attaches Tag Genome
item features. Independent of AMARS agents.

After fit, item representations are precomputed so recommend_many is a
batched dense matmul instead of per-user LightFM.predict calls.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from tqdm import tqdm

from external_baselines.config import (
    IMPLICIT_THRESHOLD,
    LIGHTFM_COMPONENTS,
    LIGHTFM_EPOCHS,
    LIGHTFM_ITEM_ALPHA,
    LIGHTFM_LOSS,
    LIGHTFM_LR,
    LIGHTFM_SCORE_USER_BATCH,
    LIGHTFM_THREADS,
    LIGHTFM_USE_GENOME,
    LIGHTFM_USER_ALPHA,
    RANDOM_SEED,
)


class LightFMBaseline:
    """Drop-in scorer: fit(train_df, ...) / predict(user_idx) / recommend_many(...)."""

    def __init__(
        self,
        no_components: int = LIGHTFM_COMPONENTS,
        loss: str = LIGHTFM_LOSS,
        epochs: int = LIGHTFM_EPOCHS,
        learning_rate: float = LIGHTFM_LR,
        item_alpha: float = LIGHTFM_ITEM_ALPHA,
        user_alpha: float = LIGHTFM_USER_ALPHA,
        use_genome: bool = LIGHTFM_USE_GENOME,
        num_threads: int = LIGHTFM_THREADS,
    ):
        self.no_components = no_components
        self.loss = loss
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.item_alpha = item_alpha
        self.user_alpha = user_alpha
        self.use_genome = use_genome
        self.num_threads = num_threads
        self.model = None
        self.n_users = 0
        self.n_items = 0
        self.item_features = None
        self.is_fitted = False
        # Cached for fast scoring: (n_items, k), (n_items,), (n_users, k), (n_users,)
        self._item_latent = None
        self._item_biases = None
        self._user_latent = None
        self._user_biases = None

    def fit(self, train_df, n_users: int, n_items: int,
            genome_matrix: np.ndarray | None = None):
        try:
            from lightfm import LightFM
        except ImportError as e:
            raise ImportError(
                "lightfm is required for LightFMBaseline. "
                "Install with: pip install -r external_baselines/requirements.txt"
            ) from e

        self.n_users, self.n_items = n_users, n_items
        pos = train_df.loc[
            train_df["rating"] >= IMPLICIT_THRESHOLD, ["user_idx", "item_idx"]
        ]
        if len(pos) == 0:
            raise ValueError("LightFM: no implicit positives in train_df")

        rows = pos["user_idx"].to_numpy(dtype=np.int32)
        cols = pos["item_idx"].to_numpy(dtype=np.int32)
        data = np.ones(len(rows), dtype=np.float32)
        interactions = sp.coo_matrix(
            (data, (rows, cols)), shape=(n_users, n_items), dtype=np.float32
        )

        if self.use_genome and genome_matrix is not None:
            identity = sp.eye(n_items, format="csr", dtype=np.float32)
            g = sp.csr_matrix(genome_matrix.astype(np.float32))
            if g.shape[0] != n_items:
                raise ValueError(
                    f"genome_matrix rows ({g.shape[0]}) != n_items ({n_items})"
                )
            self.item_features = sp.hstack([identity, g], format="csr")
        else:
            self.item_features = None

        self.model = LightFM(
            no_components=self.no_components,
            loss=self.loss,
            learning_rate=self.learning_rate,
            item_alpha=self.item_alpha,
            user_alpha=self.user_alpha,
            random_state=RANDOM_SEED,
        )
        print(
            f"Fitting LightFM (loss={self.loss}, k={self.no_components}, "
            f"epochs={self.epochs}, genome={self.item_features is not None}, "
            f"threads={self.num_threads}) ..."
        )
        self.model.fit(
            interactions,
            item_features=self.item_features,
            epochs=self.epochs,
            num_threads=self.num_threads,
            verbose=True,
        )
        self._cache_reps()
        self.is_fitted = True
        print("LightFM fitted (fast scoring cache ready).")

    def _cache_reps(self):
        """Precompute user/item latents + biases for matmul scoring."""
        m = self.model
        # LightFM stores embeddings as (n_features, no_components+1) with bias in last col
        user_embeddings = m.user_embeddings.astype(np.float32)
        item_embeddings = m.item_embeddings.astype(np.float32)
        user_biases = m.user_biases.astype(np.float32)
        item_biases = m.item_biases.astype(np.float32)

        if self.item_features is None:
            # Collaborative-only: one feature per id
            self._user_latent = user_embeddings
            self._user_biases = user_biases
            self._item_latent = item_embeddings
            self._item_biases = item_biases
        else:
            # Project feature embeddings through item_features
            # item_features: (n_items, n_item_features)
            feat = self.item_features
            self._item_latent = feat.dot(item_embeddings).astype(np.float32)
            self._item_biases = np.asarray(feat.dot(item_biases)).ravel().astype(np.float32)
            # Users remain identity features in our setup
            self._user_latent = user_embeddings[: self.n_users]
            self._user_biases = user_biases[: self.n_users]

    def predict(self, user_idx: int, item_indices: np.ndarray | None = None) -> np.ndarray:
        assert self.is_fitted and self._user_latent is not None
        u = int(user_idx)
        scores = (
            self._user_latent[u] @ self._item_latent.T
            + self._user_biases[u]
            + self._item_biases
        )
        scores = np.asarray(scores, dtype=np.float32)
        if item_indices is None:
            return scores
        return scores[np.asarray(item_indices, dtype=np.int64)]

    def recommend_many(self, user_ids, seen_items: dict, k: int) -> dict:
        assert self.is_fitted and self._user_latent is not None
        user_ids = np.asarray(list(user_ids), dtype=np.int64)
        recs = {}
        item_lat_T = self._item_latent.T  # (k, n_items)
        item_b = self._item_biases
        for start in tqdm(
            range(0, len(user_ids), LIGHTFM_SCORE_USER_BATCH),
            desc="LightFM recommend",
            leave=False,
        ):
            batch = user_ids[start:start + LIGHTFM_SCORE_USER_BATCH]
            # (B, k) @ (k, n_items) + biases
            scores = (
                self._user_latent[batch] @ item_lat_T
                + self._user_biases[batch][:, None]
                + item_b[None, :]
            )
            for row, u in enumerate(batch):
                s = np.asarray(scores[row], dtype=np.float32)
                seen = seen_items.get(int(u), set())
                if seen:
                    s = s.copy()
                    s[list(seen)] = -np.inf
                top = list(np.argpartition(-s, k)[:k])
                recs[int(u)] = sorted(top, key=lambda i: -s[i])
        return recs

    def top_k(self, user_idx: int, k: int, exclude_seen: set | None = None) -> np.ndarray:
        scores = self.predict(user_idx)
        if exclude_seen:
            scores[list(exclude_seen)] = -np.inf
        return np.argsort(scores)[::-1][:k]
