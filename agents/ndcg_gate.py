"""
agents/ndcg_gate.py
───────────────────
Ranking-label fusion gate, enabled with AMARS_GATE=ndcg.

Same logistic meta-learner as the original MSE gate, but each user's label is
the component (CF / CB / Temporal) with the highest NDCG@K on that user's
validation ratings — closer to how the paper scores the system.

Component agents stay frozen. Inference (softmax, floors, blend mode) is
unchanged. Default AMARS_GATE=mse is untouched.
"""

from __future__ import annotations

import numpy as np

from config import (
    K,
    RELEVANCE_THRESHOLD,
    FUSION_FAST_LOOKUP,
    FUSION_CB_SCALE_TO_RATINGS,
)
from evaluation.metrics import ndcg_at_k


def _val_rows(val_df, user_idx: int):
    if FUSION_FAST_LOOKUP:
        from agents.fusion_agent import _user_rows
        return _user_rows(val_df, user_idx)
    return val_df[val_df["user_idx"] == user_idx]


def _mse(pred, true) -> float:
    return float(np.mean((pred - true) ** 2))


def _mse_best_label(u, u_val, cf_agent, cb_agent, temporal_agent) -> int:
    """Same tie-break / fallback as the original MSE gate (CF=0, CB=1, Temporal=2)."""
    from agents.fusion_agent import _cb_cosine_to_rating_scale
    item_idxs = u_val["item_idx"].values
    true_r = u_val["rating"].values
    mse_cf = _mse(cf_agent.predict(u, item_idxs), true_r)
    cb_raw = cb_agent.predict(u, item_idxs)
    if FUSION_CB_SCALE_TO_RATINGS:
        mse_cb = _mse(_cb_cosine_to_rating_scale(cb_raw), true_r)
    else:
        mse_cb = _mse(cb_raw, true_r)
    mse_temp = _mse(temporal_agent.predict(u, item_idxs), true_r)
    return int(np.argmin([mse_cf, mse_cb, mse_temp]))


def _top_k_excluding(scores: np.ndarray, exclude: set, k: int) -> list:
    """Top-k item indices by score, skipping items in exclude."""
    if exclude:
        scores = scores.copy()
        scores[list(exclude)] = -np.inf
    # argpartition is enough; order within top-k matters for NDCG
    if k >= len(scores):
        order = np.argsort(scores)[::-1]
        return [int(i) for i in order if np.isfinite(scores[i])][:k]
    # Take a slightly larger pool then sort (handles -inf excluded slots)
    pool = min(len(scores), k + len(exclude) + 1)
    cand = np.argpartition(-scores, pool - 1)[:pool]
    cand = cand[np.argsort(-scores[cand])]
    out = []
    for i in cand:
        if np.isfinite(scores[i]):
            out.append(int(i))
        if len(out) >= k:
            break
    return out


def _agent_ndcg(agent, user_idx: int, relevant: set, exclude: set, k: int) -> float:
    if not relevant:
        return 0.0
    scores = agent.predict(user_idx)
    recs = _top_k_excluding(scores, exclude, k)
    return float(ndcg_at_k(recs, relevant, k))


def fit_ndcg_gate(fusion, train_df, val_df, cf_agent, cb_agent,
                  temporal_agent, n_items: int, k: int = K):
    """
    Fit `fusion` like the MSE gate, but labels = argmax validation NDCG@k
    over CF / CB / Temporal. Users with no liked validation items default to CF.
    """
    print("Building fusion gate feature matrix ...")
    X, user_ids = fusion.build_feature_matrix(
        train_df, cf_agent, cb_agent, temporal_agent)

    # train items to exclude when ranking (same idea as evaluation)
    seen_train = {
        int(u): set(g["item_idx"].tolist())
        for u, g in train_df.groupby("user_idx")
    }

    print(f"Computing per-user per-agent validation NDCG@{k} ...")
    y = []
    n_ndcg = 0
    n_mse_fallback = 0
    counts = np.zeros(3, dtype=np.int64)

    for u in user_ids:
        u_val = _val_rows(val_df, u)
        if len(u_val) == 0:
            y.append(0)
            continue

        relevant = set(
            int(i) for i, r in zip(u_val["item_idx"].values, u_val["rating"].values)
            if r >= RELEVANCE_THRESHOLD
        )
        if not relevant:
            y.append(0)  # default to CF (same as MSE path)
            continue

        exclude = seen_train.get(int(u), set())
        ndcgs = np.array([
            _agent_ndcg(cf_agent, u, relevant, exclude, k),
            _agent_ndcg(cb_agent, u, relevant, exclude, k),
            _agent_ndcg(temporal_agent, u, relevant, exclude, k),
        ], dtype=np.float64)

        # If nobody put a liked item in the top-K (all NDCG=0), argmax would
        # wrongly pick CF. Fall back to the original MSE label instead.
        # Same for exact ties at the maximum.
        mx = float(ndcgs.max())
        winners = np.flatnonzero(ndcgs == mx)
        if mx <= 0.0 or len(winners) > 1:
            best = _mse_best_label(u, u_val, cf_agent, cb_agent, temporal_agent)
            n_mse_fallback += 1
        else:
            best = int(winners[0])
            n_ndcg += 1

        y.append(best)
        counts[best] += 1

    y = np.array(y)
    X_scaled = fusion.scaler.fit_transform(X)

    print(
        f"NDCG@{k} labels: CF={counts[0]:,}  CB={counts[1]:,}  Temporal={counts[2]:,} "
        f"| unique NDCG winners={n_ndcg:,}  MSE fallback (ties/all-zero)={n_mse_fallback:,}"
    )
    print(f"Training meta-learner on {len(user_ids):,} users ...")
    fusion.clf.fit(X_scaled, y)
    fusion.is_fitted = True
    train_acc = float(fusion.clf.score(X_scaled, y))
    fusion.train_accuracy_ = train_acc
    print(f"Meta-learner training accuracy: {train_acc:.3f}")
