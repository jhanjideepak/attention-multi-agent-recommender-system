"""
evaluation/george_point2.py
───────────────────────────
George's Point 2 — fair fixed-weight baselines.

Full AMARS uses CF + CB + Temporal (+ trending prior in the gate) with
*learned per-user* weights. The paper's fixed blends use only CF+CB, so two
things change at once. This module keeps the *same scoring signals* as
Full AMARS under FUSION_BLEND_MODE and replaces only the gate with fixed
weights (same for every user):

  (e) mean of AMARS effective weights across users
  (f) validation-tuned fixed weights on the same simplex

Enabled with AMARS_GEORGE_P2=1. Default path unchanged when the flag is off.
"""

from __future__ import annotations

import numpy as np

from config import FUSION_BLEND_MODE, FUSION_TEMPORAL_BLEND_MAX
from evaluation.metrics import build_relevance, evaluate
from utils.normaliser import minmax_normalise


def effective_blend_weights(raw: dict) -> dict:
    """
    Turn gate raw weights into the weights Full AMARS actually uses when
    scoring under the current FUSION_BLEND_MODE.
    """
    mode = (FUSION_BLEND_MODE or "four_agent").strip().lower()
    w = {k: float(raw[k]) for k in ("cf", "cb", "temporal", "trending")}

    if mode == "no_trending":
        w["cf"] += w["trending"] * 0.5
        w["cb"] += w["trending"] * 0.5
        w["trending"] = 0.0
        w_temp = min(w["temporal"], FUSION_TEMPORAL_BLEND_MAX)
        w["cf"] += (w["temporal"] - w_temp) * 0.5
        w["cb"] += (w["temporal"] - w_temp) * 0.5
        w["temporal"] = w_temp
        s = w["cf"] + w["cb"] + w["temporal"]
        if s > 1e-12:
            w["cf"] /= s
            w["cb"] /= s
            w["temporal"] /= s
        return {"cf": w["cf"], "cb": w["cb"], "temporal": w["temporal"], "trending": 0.0}

    if mode in ("hybrid", "hybrid_learned"):
        # Full AMARS in these modes only scores CF+CB; Point 2 then coincides
        # with the existing CF+CB fixed blends — still return normalised pair.
        if mode == "hybrid":
            return {"cf": 0.5, "cb": 0.5, "temporal": 0.0, "trending": 0.0}
        w_cf = w["cf"] + 0.5 * (w["temporal"] + w["trending"])
        w_cb = w["cb"] + 0.5 * (w["temporal"] + w["trending"])
        s = w_cf + w_cb
        if s < 1e-12:
            w_cf, w_cb = 0.5, 0.5
        else:
            w_cf, w_cb = w_cf / s, w_cb / s
        return {"cf": w_cf, "cb": w_cb, "temporal": 0.0, "trending": 0.0}

    # four_agent
    s = sum(w.values())
    if s > 1e-12:
        for k in w:
            w[k] /= s
    return w


def mean_effective_weights(fusion, user_ids, train_df, cf_agent, cb_agent,
                           temporal_agent) -> dict:
    """Average Full-AMARS effective weights over users (George Variant A)."""
    acc = {"cf": 0.0, "cb": 0.0, "temporal": 0.0, "trending": 0.0}
    n = 0
    for u in user_ids:
        raw = fusion.get_weights(
            int(u), train_df, cf_agent, cb_agent, temporal_agent=temporal_agent)
        eff = effective_blend_weights(raw)
        for k in acc:
            acc[k] += eff[k]
        n += 1
    if n == 0:
        return {"cf": 0.5, "cb": 0.5, "temporal": 0.0, "trending": 0.0}
    return {k: acc[k] / n for k in acc}


def fuse_fixed(user_idx, cf_agent, cb_agent, temporal_agent, trending_agent,
               weights: dict, item_indices=None) -> np.ndarray:
    """Same score mix as Full AMARS, but with a fixed weight dict."""
    mode = (FUSION_BLEND_MODE or "four_agent").strip().lower()
    cf_s = minmax_normalise(cf_agent.predict(user_idx, item_indices))
    cb_s = minmax_normalise(cb_agent.predict(user_idx, item_indices))
    w = weights

    if mode in ("hybrid", "hybrid_learned", "no_trending"):
        fused = w["cf"] * cf_s + w["cb"] * cb_s
        if w.get("temporal", 0.0) > 1e-12:
            temp_s = minmax_normalise(temporal_agent.predict(user_idx, item_indices))
            fused = fused + w["temporal"] * temp_s
        return fused.astype(np.float32)

    # four_agent
    temp_s = minmax_normalise(temporal_agent.predict(user_idx, item_indices))
    trend_s = minmax_normalise(trending_agent.predict(user_idx, item_indices))
    fused = (w["cf"] * cf_s + w["cb"] * cb_s
             + w["temporal"] * temp_s + w["trending"] * trend_s)
    return fused.astype(np.float32)


def recommend_fixed(test_df, seen_items, k, cf_agent, cb_agent, temporal_agent,
                    trending_agent, weights: dict) -> dict:
    recs = {}
    for u in test_df["user_idx"].unique():
        fused = fuse_fixed(
            int(u), cf_agent, cb_agent, temporal_agent, trending_agent, weights)
        seen = seen_items.get(int(u), set())
        if seen:
            fused = fused.copy()
            fused[list(seen)] = -np.inf
        recs[int(u)] = list(np.argsort(fused)[::-1][:k])
    return recs


def _candidate_weight_grids(step: float = 0.05):
    """Yield fixed weight dicts matching the active blend mode."""
    mode = (FUSION_BLEND_MODE or "four_agent").strip().lower()

    if mode in ("hybrid", "hybrid_learned"):
        for w_cf in np.arange(0.0, 1.0 + step / 2, step):
            yield {"cf": float(w_cf), "cb": float(1.0 - w_cf),
                   "temporal": 0.0, "trending": 0.0}
        return

    if mode == "no_trending":
        # Same signals Full AMARS scores: CF, CB, Temporal (temp ≤ cap).
        temps = np.arange(0.0, FUSION_TEMPORAL_BLEND_MAX + step / 2, step)
        for w_temp in temps:
            for w_cf in np.arange(0.0, 1.0 - w_temp + step / 2, step):
                w_cb = 1.0 - w_cf - w_temp
                if w_cb < -1e-9:
                    continue
                yield {
                    "cf": float(w_cf),
                    "cb": float(max(0.0, w_cb)),
                    "temporal": float(w_temp),
                    "trending": 0.0,
                }
        return

    # four_agent: coarse grid (cf, cb, temporal; trending = remainder)
    for w_cf in np.arange(0.0, 1.0 + step / 2, step):
        for w_cb in np.arange(0.0, 1.0 - w_cf + step / 2, step):
            for w_temp in np.arange(0.0, 1.0 - w_cf - w_cb + step / 2, step):
                w_tr = 1.0 - w_cf - w_cb - w_temp
                if w_tr < -1e-9:
                    continue
                yield {
                    "cf": float(w_cf), "cb": float(w_cb),
                    "temporal": float(w_temp), "trending": float(max(0.0, w_tr)),
                }


def tune_fixed_weights(val_df, seen_items, k, cf_agent, cb_agent, temporal_agent,
                       trending_agent, step: float = 0.05):
    """George Variant B: best fixed mix on validation NDCG@K."""
    relevance = build_relevance(val_df)
    best_w, best_ndcg = None, -1.0
    for w in _candidate_weight_grids(step=step):
        recs = recommend_fixed(
            val_df, seen_items, k, cf_agent, cb_agent, temporal_agent,
            trending_agent, w)
        ndcg = evaluate(recs, relevance, k=k)["ndcg"]
        if ndcg > best_ndcg:
            best_ndcg, best_w = ndcg, w
    return best_w, best_ndcg


def format_weights(w: dict) -> str:
    parts = [f"cf={w['cf']:.2f}", f"cb={w['cb']:.2f}"]
    if w.get("temporal", 0) > 1e-9 or (FUSION_BLEND_MODE or "").strip().lower() == "no_trending":
        parts.append(f"temp={w.get('temporal', 0):.2f}")
    if w.get("trending", 0) > 1e-9:
        parts.append(f"trend={w['trending']:.2f}")
    return ", ".join(parts)
