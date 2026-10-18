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
from config import (
    FUSION_C,
    SOFTMAX_TEMPERATURE,
    RANDOM_SEED,
    FUSION_CB_SCALE_TO_RATINGS,
    FUSION_TRAIN_THREE_CLASSES,
    FUSION_TRENDING_PRIOR,
    FUSION_MAX_TRENDING_WEIGHT,
    FUSION_MIN_CF_WEIGHT,
    FUSION_MIN_CB_WEIGHT,
    FUSION_BLEND_MODE,
    FUSION_TEMPORAL_BLEND_MAX,
    FUSION_GATE,
    FUSION_BPR_FLOORS,
    FUSION_FAST_LOOKUP,
)
from utils.normaliser import minmax_normalise, softmax


# id(df) -> (df, {user_idx: row positions}); holding df keeps the id valid.
_ROW_INDEX: dict = {}


def _user_rows(df: pd.DataFrame, user_idx: int) -> pd.DataFrame:
    """Same rows, in the same order, as df[df["user_idx"] == user_idx]."""
    entry = _ROW_INDEX.get(id(df))
    if entry is None or entry[0] is not df or entry[2] != len(df):
        entry = (df, df.groupby("user_idx", sort=False).indices, len(df))
        _ROW_INDEX[id(df)] = entry
    pos = entry[1].get(user_idx)
    if pos is None:
        return df.iloc[0:0]
    return df.iloc[pos]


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
        user_rows  = (_user_rows(train_df, user_idx) if FUSION_FAST_LOOKUP
                      else train_df[train_df["user_idx"] == user_idx])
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

        The target label is the agent with lowest validation MSE on ratings.
        When FUSION_TRAIN_THREE_CLASSES is True, labels are only 0=CF, 1=CB, 2=Temporal
        (trending is added at inference via FUSION_TRENDING_PRIOR). CB MSE uses
        cosine scores mapped to [1, 5] when FUSION_CB_SCALE_TO_RATINGS is True.

        Parameters
        ----------
        train_df, val_df : DataFrames
        cf_agent, cb_agent, temporal_agent : fitted agent instances
        n_items : int
        """
        if FUSION_GATE == "bpr":
            from agents.bpr_gate import fit_bpr_gate
            fit_bpr_gate(self, train_df, val_df, cf_agent, cb_agent,
                         temporal_agent, n_items)
            return

        if FUSION_GATE == "ndcg":
            from agents.ndcg_gate import fit_ndcg_gate
            fit_ndcg_gate(self, train_df, val_df, cf_agent, cb_agent,
                          temporal_agent, n_items)
            return

        print("Building fusion meta-learner feature matrix ...")
        X, user_ids = self.build_feature_matrix(
            train_df, cf_agent, cb_agent, temporal_agent)

        print("Computing per-user per-agent validation MSE ...")
        y = []
        for u in user_ids:
            u_val = (_user_rows(val_df, u) if FUSION_FAST_LOOKUP
                     else val_df[val_df["user_idx"] == u])
            if len(u_val) == 0:
                y.append(0)   # default to CF
                continue

            item_idxs  = u_val["item_idx"].values
            true_r     = u_val["rating"].values

            mse_cf   = _mse(cf_agent.predict(u, item_idxs), true_r)
            cb_raw   = cb_agent.predict(u, item_idxs)
            if FUSION_CB_SCALE_TO_RATINGS:
                mse_cb = _mse(_cb_cosine_to_rating_scale(cb_raw), true_r)
            else:
                mse_cb = _mse(cb_raw, true_r)
            mse_temp = _mse(temporal_agent.predict(u, item_idxs), true_r)

            if FUSION_TRAIN_THREE_CLASSES:
                best = int(np.argmin([mse_cf, mse_cb, mse_temp]))
            else:
                mse_trend = mse_cf  # legacy placeholder
                best = int(np.argmin([mse_cf, mse_cb, mse_temp, mse_trend]))
            y.append(best)

        y = np.array(y)
        X_scaled = self.scaler.fit_transform(X)

        print(f"Training meta-learner on {len(user_ids):,} users ...")
        self.clf.fit(X_scaled, y)
        self.is_fitted = True

        train_acc = self.clf.score(X_scaled, y)
        self.train_accuracy_ = float(train_acc)
        print(f"Meta-learner training accuracy: {train_acc:.3f}")

    # ──────────────────────────────────────────────────────────
    # Inference
    # ──────────────────────────────────────────────────────────

    def get_weights(self, user_idx: int, train_df: pd.DataFrame,
                    cf_agent, cb_agent, *, temporal_agent) -> dict:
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
        use_bpr = FUSION_GATE == "bpr"
        if not use_bpr:
            probs = self.clf.predict_proba(feat_s)[0]  # aligned with clf.classes_

        if FUSION_TRAIN_THREE_CLASSES or use_bpr:
            if use_bpr:
                w123 = self.clf.weights(feat_s)[0].astype(np.float32)
            else:
                # 3-way softmax over CF / CB / Temporal, then reserve mass for trending.
                full3 = np.zeros(3, dtype=np.float64)
                for i, c in enumerate(self.clf.classes_):
                    ci = int(c)
                    if ci < 3:
                        full3[ci] = probs[i]
                if full3.sum() < 1e-12:
                    full3[:] = 1.0 / 3.0
                w123 = softmax(full3.astype(np.float32), temperature=self.temperature)
            prior = float(FUSION_TRENDING_PRIOR)
            w = np.array(
                [
                    w123[0] * (1.0 - prior),
                    w123[1] * (1.0 - prior),
                    w123[2] * (1.0 - prior),
                    prior,
                ],
                dtype=np.float32,
            )
            # Cap trending; put excess back on CF/CB/Temporal proportionally.
            if w[3] > FUSION_MAX_TRENDING_WEIGHT:
                excess = w[3] - FUSION_MAX_TRENDING_WEIGHT
                w[3] = FUSION_MAX_TRENDING_WEIGHT
                head = w[:3].sum()
                if head > 1e-8:
                    w[:3] += excess * (w[:3] / head)
                else:
                    w[:3] += excess / 3.0
            # Floors for CF and CB so fusion cannot wipe the strong baselines.
            if not use_bpr or FUSION_BPR_FLOORS:
                w[0] = max(w[0], FUSION_MIN_CF_WEIGHT)
                w[1] = max(w[1], FUSION_MIN_CB_WEIGHT)
            w /= w.sum()
            return dict(zip(self.AGENT_NAMES, w))

        # Legacy: 4-class probabilities mapped to [CF, CB, Temporal, Trending]
        full_probs = np.zeros(4, dtype=np.float32)
        for i, c in enumerate(self.clf.classes_):
            full_probs[int(c)] = probs[i]
        weights = softmax(full_probs, temperature=self.temperature)
        return dict(zip(self.AGENT_NAMES, weights))

    def fuse(self, user_idx: int, train_df: pd.DataFrame,
             cf_agent, cb_agent, temporal_agent, trending_agent,
             item_indices: np.ndarray = None) -> np.ndarray:
        """
        Compute fused recommendation scores for a user.

        Blending strategy is set by FUSION_BLEND_MODE in config.py.
        """
        n = len(item_indices) if item_indices is not None else cf_agent.n_items
        cf_s = minmax_normalise(cf_agent.predict(user_idx, item_indices))
        cb_s = minmax_normalise(cb_agent.predict(user_idx, item_indices))

        mode = (FUSION_BLEND_MODE or "four_agent").strip().lower()

        if mode == "hybrid":
            return (0.5 * cf_s + 0.5 * cb_s).astype(np.float32)

        if mode == "hybrid_learned":
            w = self.get_weights(
                user_idx, train_df, cf_agent, cb_agent,
                temporal_agent=temporal_agent)
            w_cf = w["cf"] + 0.5 * (w["temporal"] + w["trending"])
            w_cb = w["cb"] + 0.5 * (w["temporal"] + w["trending"])
            s = w_cf + w_cb
            if s < 1e-8:
                w_cf, w_cb = 0.5, 0.5
            else:
                w_cf, w_cb = w_cf / s, w_cb / s
            return (w_cf * cf_s + w_cb * cb_s).astype(np.float32)

        if mode == "no_trending":
            w = self.get_weights(
                user_idx, train_df, cf_agent, cb_agent,
                temporal_agent=temporal_agent)
            w_adj = w.copy()
            w_adj["cf"] += w["trending"] * 0.5
            w_adj["cb"] += w["trending"] * 0.5
            w_adj["trending"] = 0.0
            w_temp = min(w_adj["temporal"], FUSION_TEMPORAL_BLEND_MAX)
            w_adj["cf"] += (w_adj["temporal"] - w_temp) * 0.5
            w_adj["cb"] += (w_adj["temporal"] - w_temp) * 0.5
            w_adj["temporal"] = w_temp
            temp_s = minmax_normalise(temporal_agent.predict(user_idx, item_indices))
            fused = (w_adj["cf"] * cf_s + w_adj["cb"] * cb_s
                     + w_adj["temporal"] * temp_s)
            return fused.astype(np.float32)

        # "four_agent" — original behaviour
        w = self.get_weights(
            user_idx, train_df, cf_agent, cb_agent,
            temporal_agent=temporal_agent)
        scores = {
            "cf": cf_s,
            "cb": cb_s,
            "temporal": minmax_normalise(temporal_agent.predict(user_idx, item_indices)),
            "trending": minmax_normalise(trending_agent.predict(user_idx, item_indices)),
        }
        fused = np.zeros(n, dtype=np.float32)
        for agent_name, agent_scores in scores.items():
            fused += w[agent_name] * agent_scores
        return fused


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _mse(pred: np.ndarray, true: np.ndarray) -> float:
    """Mean squared error (returns large value if empty)."""
    if len(pred) == 0:
        return 1e9
    return float(np.mean((pred - true) ** 2))


def _cb_cosine_to_rating_scale(cb_pred: np.ndarray) -> np.ndarray:
    """
    Map content similarity scores to roughly the rating scale [1, 5] per call
    (typically one user's validation slice). Lets MSE vs stars be meaningful.
    """
    cb_pred = np.asarray(cb_pred, dtype=np.float32)
    lo, hi = float(cb_pred.min()), float(cb_pred.max())
    if hi - lo < 1e-8:
        return np.full_like(cb_pred, 3.0, dtype=np.float32)
    return (1.0 + 4.0 * (cb_pred - lo) / (hi - lo + 1e-8)).astype(np.float32)
