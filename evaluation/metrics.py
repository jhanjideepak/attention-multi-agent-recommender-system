"""
evaluation/metrics.py
──────────────────────
Standard top-K recommendation metrics: Precision@K, Recall@K, NDCG@K, Coverage.

All functions accept ranked lists of item indices and a set of relevant items.
Relevance threshold (≥4★) is applied upstream; here we only receive sets.
"""

import numpy as np
from typing import List, Set


# ─────────────────────────────────────────────────────────────────────────────
# Per-user metrics
# ─────────────────────────────────────────────────────────────────────────────

def precision_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """Fraction of top-k recommendations that are relevant."""
    top_k = recommended[:k]
    hits  = sum(1 for item in top_k if item in relevant)
    return hits / k


def recall_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """Fraction of all relevant items captured in the top-k."""
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    hits  = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def dcg_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """Discounted Cumulative Gain at K."""
    dcg = 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            dcg += 1.0 / np.log2(rank + 1)
    return dcg


def ndcg_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """Normalised DCG at K (DCG / IDCG)."""
    ideal = sorted(
        [1.0 / np.log2(r + 1) for r in range(1, min(len(relevant), k) + 1)],
        reverse=True,
    )
    idcg = sum(ideal)
    if idcg == 0:
        return 0.0
    return dcg_at_k(recommended, relevant, k) / idcg


# ─────────────────────────────────────────────────────────────────────────────
# Aggregate evaluation over all users
# ─────────────────────────────────────────────────────────────────────────────

def per_user_metrics(recommendations: dict, relevance: dict,
                     k: int = 10) -> dict:
    """
    Per-user Precision@K, Recall@K, NDCG@K for users with ≥1 relevant item.

    Returns
    -------
    dict  user_idx -> {'precision', 'recall', 'ndcg'}
    """
    out = {}
    for user_idx, recs in recommendations.items():
        rel = relevance.get(user_idx, set())
        if not rel:
            continue
        out[user_idx] = {
            "precision": precision_at_k(recs, rel, k),
            "recall":    recall_at_k(recs, rel, k),
            "ndcg":      ndcg_at_k(recs, rel, k),
        }
    return out


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000,
                 ci: float = 0.95, seed: int = 42) -> tuple:
    """
    Percentile bootstrap CI for the mean of per-user metric values.

    Returns
    -------
    (mean, lower, upper)
    """
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    n = len(values)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample = values[rng.integers(0, n, size=n)]
        boots[b] = sample.mean()
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boots, [alpha, 1.0 - alpha])
    return float(values.mean()), float(lo), float(hi)


def evaluate(recommendations: dict, relevance: dict,
             k: int = 10, n_items: int = None) -> dict:
    """
    Compute mean Precision@K, Recall@K, NDCG@K and catalogue Coverage.

    Parameters
    ----------
    recommendations : dict { user_idx -> List[int] }  ranked item lists
    relevance       : dict { user_idx -> Set[int]  }  relevant item sets (≥4★)
    k               : int   evaluation cutoff
    n_items         : int   total catalogue size (for coverage computation)

    Returns
    -------
    dict with keys: precision, recall, ndcg, coverage
    """
    precisions, recalls, ndcgs = [], [], []
    all_recommended = set()

    for user_idx, recs in recommendations.items():
        rel = relevance.get(user_idx, set())
        if not rel:
            continue   # skip users with no relevant items in test set

        precisions.append(precision_at_k(recs, rel, k))
        recalls.append(recall_at_k(recs, rel, k))
        ndcgs.append(ndcg_at_k(recs, rel, k))
        all_recommended.update(recs[:k])

    coverage = len(all_recommended) / n_items if n_items else None

    results = {
        "precision": float(np.mean(precisions)) if precisions else 0.0,
        "recall":    float(np.mean(recalls))    if recalls    else 0.0,
        "ndcg":      float(np.mean(ndcgs))      if ndcgs      else 0.0,
        "coverage":  float(coverage)            if coverage is not None else 0.0,
        "n_users_evaluated": len(precisions),
    }
    return results


def build_relevance(test_df, threshold: float = 4.0) -> dict:
    """
    Build { user_idx -> set of relevant item_idx } from the test split.
    An item is relevant if its rating >= threshold.
    """
    rel = {}
    for _, row in test_df[test_df["rating"] >= threshold].iterrows():
        u = int(row["user_idx"])
        i = int(row["item_idx"])
        rel.setdefault(u, set()).add(i)
    return rel


def print_results(results: dict, label: str = ""):
    prefix = f"[{label}] " if label else ""
    print(f"{prefix}Precision@10: {results['precision']:.4f} | "
          f"Recall@10: {results['recall']:.4f} | "
          f"NDCG@10: {results['ndcg']:.4f} | "
          f"Coverage: {results['coverage']:.4f} | "
          f"Users: {results['n_users_evaluated']:,}")
