"""
evaluation/user_segmentation.py
───────────────────────────────
RQ4: bucket test users by train rating count; per-segment NDCG@10 and mean fusion weights.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from evaluation.metrics import ndcg_at_k


# Post-filter all users have >=5 train ratings (MIN_USER_RATINGS).
SEGMENT_BUCKETS = (
    ("sparse (5-20)", 5, 20),
    ("medium (21-100)", 21, 100),
    ("dense (>100)", 101, None),
)


def bucket_for_n_train(n_train: int) -> Optional[str]:
    for label, lo, hi in SEGMENT_BUCKETS:
        if n_train >= lo and (hi is None or n_train <= hi):
            return label
    return None


def train_rating_counts(train_df: pd.DataFrame) -> Dict[int, int]:
    return train_df.groupby("user_idx").size().astype(int).to_dict()


def run_user_segmentation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    relevance: dict,
    recs_amars: dict,
    recs_cf: dict,
    recs_hybrid: dict,
    fusion_agent,
    cf_agent,
    cb_agent,
    temporal_agent,
    k: int = 10,
) -> List[dict]:
    """Per-segment mean NDCG@10 (three systems) and mean fusion weights."""
    counts = train_rating_counts(train_df)
    eval_users = [u for u in test_df["user_idx"].unique() if relevance.get(u)]

    rows = []
    for label, _, _ in SEGMENT_BUCKETS:
        users = [u for u in eval_users if bucket_for_n_train(counts.get(u, 0)) == label]
        if not users:
            rows.append({"segment": label, "n_users": 0, "mean_n_train": 0.0})
            continue

        def _mean_ndcg(recs: dict) -> float:
            vals = [ndcg_at_k(recs[u], relevance[u], k) for u in users if u in recs]
            return float(np.mean(vals)) if vals else 0.0

        w_cf, w_cb, w_temp, w_trend = [], [], [], []
        for u in users:
            w = fusion_agent.get_weights(
                u, train_df, cf_agent, cb_agent, temporal_agent=temporal_agent)
            w_cf.append(w["cf"])
            w_cb.append(w["cb"])
            w_temp.append(w["temporal"])
            w_trend.append(w["trending"])

        rows.append({
            "segment": label,
            "n_users": len(users),
            "mean_n_train": float(np.mean([counts[u] for u in users])),
            "ndcg_amars": _mean_ndcg(recs_amars),
            "ndcg_cf_only": _mean_ndcg(recs_cf),
            "ndcg_hybrid_0505": _mean_ndcg(recs_hybrid),
            "mean_weight_cf": float(np.mean(w_cf)),
            "mean_weight_cb": float(np.mean(w_cb)),
            "mean_weight_temporal": float(np.mean(w_temp)),
            "mean_weight_trending": float(np.mean(w_trend)),
        })

    return rows
