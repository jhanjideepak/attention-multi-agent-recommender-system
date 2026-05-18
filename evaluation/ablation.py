"""
evaluation/ablation.py
───────────────────────
Ablation study — isolate the marginal contribution of each agent.

Runs the following configurations and records NDCG@10:
  - Full AMARS (all 6 agents)
  - CF only
  - CB only
  - CF + CB (no attention, equal weights)
  - AMARS without Temporal Agent
  - AMARS without Trending Agent
  - AMARS without Explanation (structural, not metric-impacting)

The key comparison is: Full AMARS vs Fixed-weight CF+CB blend,
which directly tests whether learned per-user attention outperforms static blending.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Set

from evaluation.metrics import evaluate, build_relevance, print_results
from utils.normaliser import minmax_normalise
from config import K, RELEVANCE_THRESHOLD


def run_ablation(test_df: pd.DataFrame, train_df: pd.DataFrame,
                 cf_agent, cb_agent, temporal_agent, trending_agent,
                 fusion_agent,
                 n_items: int, k: int = K) -> Dict[str, dict]:
    """
    Run all ablation configurations and return a dict of results.

    Returns
    -------
    dict { config_name -> metrics_dict }
    """
    relevance = build_relevance(test_df, threshold=RELEVANCE_THRESHOLD)
    seen_items = _build_seen(train_df)

    results = {}

    print("\n=== Ablation Study ===\n")

    # 1. Full AMARS
    recs = _recommend_fused(test_df, train_df, fusion_agent,
                             cf_agent, cb_agent, temporal_agent, trending_agent,
                             seen_items, n_items, k)
    results["Full AMARS"] = evaluate(recs, relevance, k=k, n_items=n_items)
    print_results(results["Full AMARS"], "Full AMARS")

    # 2. CF only
    recs = _recommend_single(test_df, cf_agent, seen_items, n_items, k)
    results["CF only"] = evaluate(recs, relevance, k=k, n_items=n_items)
    print_results(results["CF only"], "CF only")

    # 3. CB only
    recs = _recommend_single(test_df, cb_agent, seen_items, n_items, k)
    results["CB only"] = evaluate(recs, relevance, k=k, n_items=n_items)
    print_results(results["CB only"], "CB only")

    # 4. CF + CB equal weight (no attention)
    recs = _recommend_equal_blend(test_df, cf_agent, cb_agent, seen_items, n_items, k)
    results["CF+CB fixed blend"] = evaluate(recs, relevance, k=k, n_items=n_items)
    print_results(results["CF+CB fixed blend"], "CF+CB fixed blend")

    # 5. AMARS without Temporal
    recs = _recommend_fused_no_temporal(
        test_df, train_df, fusion_agent,
        cf_agent, cb_agent, temporal_agent, trending_agent, seen_items, n_items, k)
    results["AMARS – Temporal"] = evaluate(recs, relevance, k=k, n_items=n_items)
    print_results(results["AMARS – Temporal"], "AMARS – Temporal")

    # 6. AMARS without Trending
    recs = _recommend_fused_no_trending(
        test_df, train_df, fusion_agent,
        cf_agent, cb_agent, temporal_agent, seen_items, n_items, k)
    results["AMARS – Trending"] = evaluate(recs, relevance, k=k, n_items=n_items)
    print_results(results["AMARS – Trending"], "AMARS – Trending")

    # Delta NDCG summary
    full_ndcg = results["Full AMARS"]["ndcg"]
    print("\n=== ΔNDCG vs Full AMARS ===")
    for name, res in results.items():
        delta = res["ndcg"] - full_ndcg
        print(f"  {name:<25} ΔNDCG = {delta:+.4f}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_seen(train_df: pd.DataFrame) -> dict:
    """Build { user_idx -> set of item_idx } for seen items."""
    seen = {}
    for u, group in train_df.groupby("user_idx"):
        seen[u] = set(group["item_idx"].values)
    return seen


def _recommend_single(test_df, agent, seen_items, n_items, k) -> dict:
    recs = {}
    for u in test_df["user_idx"].unique():
        scores = agent.predict(u)
        seen   = seen_items.get(u, set())
        scores[list(seen)] = -np.inf
        recs[u] = list(np.argsort(scores)[::-1][:k])
    return recs


def _recommend_equal_blend(test_df, cf_agent, cb_agent,
                            seen_items, n_items, k) -> dict:
    recs = {}
    for u in test_df["user_idx"].unique():
        cf_s  = minmax_normalise(cf_agent.predict(u))
        cb_s  = minmax_normalise(cb_agent.predict(u))
        fused = 0.5 * cf_s + 0.5 * cb_s
        seen  = seen_items.get(u, set())
        fused[list(seen)] = -np.inf
        recs[u] = list(np.argsort(fused)[::-1][:k])
    return recs


def _recommend_fused(test_df, train_df, fusion_agent,
                     cf_agent, cb_agent, temporal_agent, trending_agent,
                     seen_items, n_items, k) -> dict:
    recs = {}
    for u in test_df["user_idx"].unique():
        fused = fusion_agent.fuse(u, train_df, cf_agent, cb_agent,
                                  temporal_agent, trending_agent)
        seen  = seen_items.get(u, set())
        fused[list(seen)] = -np.inf
        recs[u] = list(np.argsort(fused)[::-1][:k])
    return recs


def _recommend_fused_no_temporal(test_df, train_df, fusion_agent,
                                  cf_agent, cb_agent, temporal_agent, trending_agent,
                                  seen_items, n_items, k) -> dict:
    """Replace temporal scores with CF scores (zero out temporal contribution)."""
    recs = {}
    for u in test_df["user_idx"].unique():
        w = fusion_agent.get_weights(
            u, train_df, cf_agent, cb_agent,
            temporal_agent=temporal_agent)
        # Redistribute temporal weight equally to CF and CB
        w_adj = w.copy()
        w_adj["cf"]       += w["temporal"] * 0.5
        w_adj["cb"]       += w["temporal"] * 0.5
        w_adj["temporal"]  = 0.0

        cf_s   = minmax_normalise(cf_agent.predict(u))
        cb_s   = minmax_normalise(cb_agent.predict(u))
        trend_s = minmax_normalise(trending_agent.predict(u))
        fused  = (w_adj["cf"] * cf_s + w_adj["cb"] * cb_s
                  + w_adj["trending"] * trend_s)

        seen  = seen_items.get(u, set())
        fused[list(seen)] = -np.inf
        recs[u] = list(np.argsort(fused)[::-1][:k])
    return recs


def _recommend_fused_no_trending(test_df, train_df, fusion_agent,
                                  cf_agent, cb_agent, temporal_agent,
                                  seen_items, n_items, k) -> dict:
    """Exclude trending agent; redistribute its weight to CF and CB."""
    recs = {}
    for u in test_df["user_idx"].unique():
        w = fusion_agent.get_weights(
            u, train_df, cf_agent, cb_agent,
            temporal_agent=temporal_agent)
        w_adj = w.copy()
        w_adj["cf"]      += w["trending"] * 0.5
        w_adj["cb"]      += w["trending"] * 0.5
        w_adj["trending"] = 0.0

        cf_s   = minmax_normalise(cf_agent.predict(u))
        cb_s   = minmax_normalise(cb_agent.predict(u))
        temp_s = minmax_normalise(temporal_agent.predict(u))
        fused  = (w_adj["cf"] * cf_s + w_adj["cb"] * cb_s
                  + w_adj["temporal"] * temp_s)

        seen  = seen_items.get(u, set())
        fused[list(seen)] = -np.inf
        recs[u] = list(np.argsort(fused)[::-1][:k])
    return recs
