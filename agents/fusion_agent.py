"""
agents/fusion_agent.py
───────────────────────
Attention Fusion Agent — per-user dynamic agent weighting.

This is the architectural innovation of AMARS. Instead of a fixed CF-CB blend,
a logistic regression meta-learner is trained on per-user context features to
predict which agent achieves lower prediction error for that user. Predicted
probabilities are passed through a sharpened softmax to produce agent weights.

User context feature vector (7 features):
    1. log(1 + n_ratings)                — rating density
    2. mean_rating                        — average rating
    3. std_rating                         — rating variability
    4. cf_confidence  (L2 norm U_u)       — CF signal strength
    5. cb_confidence  (L2 norm P_u)       — CB signal strength
    6. recency_score                      — proportion of ratings in last 90d
    7. cf_cb_ratio  (cf_conf / cb_conf)   — relative agent reliability

Fused score:
    score_fused(u,i) = Σ_a  w_a * norm(score_a(u,i))
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from config import FUSION_C, SOFTMAX_TEMPERATURE, RANDOM_SEED
from utils.normaliser import minmax_normalise, softmax


class FusionAgent:
    """Logistic meta-learner for per-user dynamic agent weighting."""

    AGENT_NAMES = ["cf", "cb", "temporal", "trending"]

    def __init__(self, C: float = FUSION_C,
                 temperature: float = SOFTMAX_TEMPERATURE):
        self.C           = C
        self.temperature = temperature
        self.clf         = LogisticRegression(C=C, max_iter=500,
                                              random_state=RANDOM_SEED,
                                              multi_class="multinomial",
                                              solver="lbfgs")
        self.scaler      = StandardScaler()
        self.is_fitted   = False

    # ──────────────────────────────────────────────────────────
    # Feature extraction
    # ──────────────────────────────────────────────────────────

    def extract_features(self, user_idx: int, train_df: pd.DataFrame,
                          cf_agent, cb_agent, temporal_agent) -> np.ndarray:
        """
        Build the 7-element user context feature vector.

        Parameters
        ----------
        user_idx       : int
        train_df       : full training DataFrame
        cf_agent       : fitted CFAgent
        cb_agent       : fitted CBAgent
        temporal_agent : fitted TemporalAgent
        """
        user_rows  = train_df[train_df["user_idx"] == user_idx]
        n_ratings  = len(user_rows)
        mean_r     = float(user_rows["rating"].mean()) if n_ratings > 0 else 0.0
        std_r      = float(user_rows["rating"].std())  if n_ratings > 1 else 0.0

        cf_conf    = cf_agent.confidence(user_idx)
        cb_conf    = cb_agent.confidence(user_idx)
        recency    = temporal_agent.get_recency_score(user_idx)
        ratio      = cf_conf / (cb_conf + 1e-8)

        return np.array([
            np.log1p(n_ratings),
            mean_r,
            std_r,
            cf_conf,
            cb_conf,
            recency,
            ratio,
        ], dtype=np.float32)

    def build_feature_matrix(self, train_df: pd.DataFrame,
                              cf_agent, cb_agent, temporal_agent) -> np.ndarray:
        """Build feature matrix for all users (for meta-learner training)."""
        user_ids = sorted(train_df["user_idx"].unique())
        X = np.vstack([
            self.extract_features(u, train_df, cf_agent, cb_agent, temporal_agent)
            for u in user_ids
        ])
        return X, user_ids

    # ──────────────────────────────────────────────────────────
    # Training
    # ──────────────────────────────────────────────────────────

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
            cf_agent, cb_agent, temporal_agent, n_items: int):
        """
        Train the meta-learner using per-user MSE on the validation set.

        The target label for each user is the index of the agent (0=CF, 1=CB,
        2=Temporal, 3=Trending) with the lowest mean squared error on val_df.

        Parameters
        ----------
        train_df, val_df : DataFrames
        cf_agent, cb_agent, temporal_agent : fitted agent instances
        n_items : int
        """
        print("Building fusion meta-learner feature matrix ...")
        X, user_ids = self.build_feature_matrix(
            train_df, cf_agent, cb_agent, temporal_agent)

        print("Computing per-user per-agent validation MSE ...")
        y = []
        for u in user_ids:
            u_val = val_df[val_df["user_idx"] == u]
            if len(u_val) == 0:
                y.append(0)   # default to CF
                continue

            item_idxs  = u_val["item_idx"].values
            true_r     = u_val["rating"].values

            mse_cf   = _mse(cf_agent.predict(u, item_idxs), true_r)
            mse_cb   = _mse(cb_agent.predict(u, item_idxs), true_r)
            mse_temp = _mse(temporal_agent.predict(u, item_idxs), true_r)
            # Trending not compared by MSE (ordinal not comparable to ratings)
            mse_trend = mse_cf  # placeholder: treat equally with CF

            best = int(np.argmin([mse_cf, mse_cb, mse_temp, mse_trend]))
            y.append(best)

        y = np.array(y)
        X_scaled = self.scaler.fit_transform(X)

        print(f"Training meta-learner on {len(user_ids):,} users ...")
        self.clf.fit(X_scaled, y)
        self.is_fitted = True

        train_acc = self.clf.score(X_scaled, y)
        print(f"Meta-learner training accuracy: {train_acc:.3f}")

    # ──────────────────────────────────────────────────────────
    # Inference
    # ──────────────────────────────────────────────────────────

    def get_weights(self, user_idx: int, train_df: pd.DataFrame,
                    cf_agent, cb_agent, temporal_agent) -> dict:
        """
        Compute per-user attention weights over all four agents.

        Returns
        -------
        dict  { 'cf': float, 'cb': float, 'temporal': float, 'trending': float }
              values sum to 1.0
        """
        assert self.is_fitted
        feat    = self.extract_features(user_idx, train_df, cf_agent,
                                        cb_agent, temporal_agent)
        feat_s  = self.scaler.transform(feat.reshape(1, -1))
        probs   = self.clf.predict_proba(feat_s)[0]   # (n_classes,)

        # Align probabilities to [CF, CB, Temporal, Trending]
        n_classes = len(self.clf.classes_)
        full_probs = np.zeros(4, dtype=np.float32)
        for i, c in enumerate(self.clf.classes_):
            full_probs[c] = probs[i]

        weights = softmax(full_probs, temperature=self.temperature)
        return dict(zip(self.AGENT_NAMES, weights))

    def fuse(self, user_idx: int, train_df: pd.DataFrame,
             cf_agent, cb_agent, temporal_agent, trending_agent,
             item_indices: np.ndarray = None) -> np.ndarray:
        """
        Compute fused recommendation scores for a user.

        score_fused(u, i) = Σ_a  w_a * minmax_norm(score_a(u, i))

        Returns
        -------
        np.ndarray  shape (n_items or len(item_indices),)
        """
        w = self.get_weights(user_idx, train_df, cf_agent, cb_agent, temporal_agent)

        scores = {
            "cf":       cf_agent.predict(user_idx, item_indices),
            "cb":       cb_agent.predict(user_idx, item_indices),
            "temporal": temporal_agent.predict(user_idx, item_indices),
            "trending": trending_agent.predict(user_idx, item_indices),
        }

        fused = np.zeros(
            len(item_indices) if item_indices is not None
            else cf_agent.n_items, dtype=np.float32)

        for agent_name, agent_scores in scores.items():
            fused += w[agent_name] * minmax_normalise(agent_scores)

        return fused


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _mse(pred: np.ndarray, true: np.ndarray) -> float:
    """Mean squared error (returns large value if empty)."""
    if len(pred) == 0:
        return 1e9
    return float(np.mean((pred - true) ** 2))
