"""
AMARS thesis-style evaluation on Amazon Video Games.

Uses existing agents/metrics unchanged. Light category matrix replaces Tag Genome
for CBAgent only (passed as genome_matrix argument).

Outputs → outputs/amazon_videogames/amars/  (does not touch MovieLens outputs)

Usage:
    python -m amazon_eval.run_amars
    python -m amazon_eval.run_amars --quick
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np

from config import (
    K, RANDOM_SEED, RELEVANCE_THRESHOLD, FUSION_BLEND_MODE,
    FUSION_GATE, FUSION_BPR_FLOORS, FUSION_FAST_LOOKUP, GEORGE_P2,
)
from agents import CFAgent, CBAgent, TemporalAgent, TrendingAgent, FusionAgent
from evaluation.metrics import build_relevance, evaluate, per_user_metrics, bootstrap_ci
from evaluation.ablation import (
    _build_seen,
    _recommend_single,
    _recommend_equal_blend,
    _recommend_fused,
)
from evaluation.user_segmentation import run_user_segmentation
from evaluation.thesis_report import write_thesis_report
from utils.normaliser import minmax_normalise

from amazon_eval.config import AMARS_OUTPUT_DIR, N_BOOTSTRAP
from amazon_eval.prepare import prepare_amazon


def _recommend_weighted_blend(test_df, cf_agent, cb_agent, seen_items, k, w_cf: float):
    w_cb = 1.0 - w_cf
    recs = {}
    for u in test_df["user_idx"].unique():
        cf_s = minmax_normalise(cf_agent.predict(u))
        cb_s = minmax_normalise(cb_agent.predict(u))
        fused = w_cf * cf_s + w_cb * cb_s
        seen = seen_items.get(u, set())
        fused[list(seen)] = -np.inf
        recs[u] = list(np.argsort(fused)[::-1][:k])
    return recs


def _tune_cf_weight(val_df, cf_agent, cb_agent, seen_items, k, step=0.05):
    relevance = build_relevance(val_df)
    best_w, best_ndcg = 0.5, -1.0
    for w in np.arange(0.0, 1.0 + step / 2, step):
        recs = _recommend_weighted_blend(
            val_df, cf_agent, cb_agent, seen_items, k, w_cf=float(w)
        )
        ndcg = evaluate(recs, relevance, k=k)["ndcg"]
        if ndcg > best_ndcg:
            best_ndcg, best_w = ndcg, float(w)
    return best_w, best_ndcg


def _metrics_with_ci(recs, relevance, k, n_items, n_boot=1000):
    agg = evaluate(recs, relevance, k=k, n_items=n_items)
    pu = per_user_metrics(recs, relevance, k=k)
    prec = np.array([m["precision"] for m in pu.values()])
    rec = np.array([m["recall"] for m in pu.values()])
    ndcg = np.array([m["ndcg"] for m in pu.values()])
    p_mean, p_lo, p_hi = bootstrap_ci(prec, n_boot=n_boot, seed=RANDOM_SEED)
    r_mean, r_lo, r_hi = bootstrap_ci(rec, n_boot=n_boot, seed=RANDOM_SEED + 1)
    n_mean, n_lo, n_hi = bootstrap_ci(ndcg, n_boot=n_boot, seed=RANDOM_SEED + 2)
    return {
        "precision": p_mean, "precision_lo": p_lo, "precision_hi": p_hi,
        "recall": r_mean, "recall_lo": r_lo, "recall_hi": r_hi,
        "ndcg": n_mean, "ndcg_lo": n_lo, "ndcg_hi": n_hi,
        "coverage": agg["coverage"],
        "n_users_evaluated": agg["n_users_evaluated"],
    }


def _export_fusion_coefficients(fusion, path: Path):
    from evaluation.fusion_coef_export import write_fusion_coefficients_csv
    write_fusion_coefficients_csv(fusion.clf, path)


def run_amazon_amars(n_boot: int = N_BOOTSTRAP, quick: bool = False):
    np.random.seed(RANDOM_SEED)
    AMARS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str):
        print(msg)
        log_lines.append(msg)

    _log("=== AMARS on Amazon Video Games (light category CB) ===")
    gate_extra = ""
    if FUSION_GATE == "bpr":
        gate_extra = f" (CF/CB floors {'on' if FUSION_BPR_FLOORS else 'off'})"
    elif FUSION_GATE == "ndcg":
        gate_extra = " (labels = best validation NDCG@K)"
    _log(f"Fusion gate: {FUSION_GATE}{gate_extra}")
    _log(f"Fast user lookup (AMARS_FAST): {'on' if FUSION_FAST_LOOKUP else 'off'}")
    _log(f"George Point 2 (fixed same-signal blends): {'on' if GEORGE_P2 else 'off'}")
    _log(f"Outputs → {AMARS_OUTPUT_DIR}")
    _log("Loading / preprocessing Amazon (MovieLens outputs untouched) ...")
    bundle, category_matrix, feature_names = prepare_amazon()

    train_df = bundle["train"]
    val_df = bundle["val"]
    test_df = bundle["test"]
    n_users, n_items = bundle["n_users"], bundle["n_items"]
    mu = bundle["mu"]

    if quick:
        # Evaluate on a subset of test users only (agents still fit on full train)
        users = np.sort(test_df["user_idx"].unique())[:2000]
        test_df = test_df[test_df["user_idx"].isin(users)].copy()
        _log(f"QUICK mode: evaluating {len(users):,} test users")

    _log(f"Train/val/test: {len(train_df):,} / {len(val_df):,} / {len(test_df):,}")
    _log(f"Catalogue: {n_items:,} items | Users: {n_users:,}")
    _log(f"Light category CB features: {category_matrix.shape[1]} ({len(feature_names)} names)")

    _log("Fitting agents (unchanged AMARS code; category matrix → CB) ...")
    cf = CFAgent()
    cf.fit(train_df, n_users, n_items, mu, bundle["user_bias"], bundle["item_bias"])
    cb = CBAgent()
    cb.fit(train_df, category_matrix, mu)  # light category CB
    temporal = TemporalAgent()
    temporal.fit(train_df, n_users, n_items, mu, bundle["user_bias"], bundle["item_bias"])
    trending = TrendingAgent()
    trending.fit(train_df, n_items, bundle["genre_matrix"])
    fusion = FusionAgent()
    fusion.fit(train_df, val_df, cf, cb, temporal, n_items)
    fusion_train_accuracy = fusion.train_accuracy_

    seen = _build_seen(train_df)
    test_rel = build_relevance(test_df)

    _log("Tuning CF/CB blend on validation NDCG@10 ...")
    best_w, val_ndcg = _tune_cf_weight(val_df, cf, cb, seen, K)
    _log(f"  Best w_cf = {best_w:.2f}  (val NDCG@10 = {val_ndcg:.4f})")

    recs_cf = _recommend_single(test_df, cf, seen, n_items, K)
    recs_hybrid = _recommend_equal_blend(test_df, cf, cb, seen, n_items, K)
    recs_amars = _recommend_fused(
        test_df, train_df, fusion, cf, cb, temporal, trending, seen, n_items, K
    )

    configs = {
        "(a) CF only": recs_cf,
        "(b) CB only (light category)": _recommend_single(test_df, cb, seen, n_items, K),
        "(c) CF+CB 0.5/0.5": recs_hybrid,
        f"(d) CF+CB val-tuned (w_cf={best_w:.2f})": _recommend_weighted_blend(
            test_df, cf, cb, seen, K, w_cf=best_w
        ),
        "Full AMARS": recs_amars,
    }

    if GEORGE_P2:
        from evaluation.george_point2 import (
            mean_effective_weights, tune_fixed_weights, recommend_fixed,
            format_weights,
        )
        _log("\n=== George Point 2: fixed blends with same signals as Full AMARS ===")
        users_for_mean = np.sort(train_df["user_idx"].unique())
        w_mean = mean_effective_weights(
            fusion, users_for_mean, train_df, cf, cb, temporal)
        _log(f"  (e) mean AMARS weights: {format_weights(w_mean)}")
        _log("  (f) tuning fixed same-signal mix on validation NDCG@10 ...")
        w_tuned, val_ndcg_p2 = tune_fixed_weights(
            val_df, seen, K, cf, cb, temporal, trending)
        _log(f"  (f) best fixed weights: {format_weights(w_tuned)} "
             f"(val NDCG@10 = {val_ndcg_p2:.4f})")
        configs[f"(e) Fixed same-signal (mean; {format_weights(w_mean)})"] = (
            recommend_fixed(test_df, seen, K, cf, cb, temporal, trending, w_mean))
        configs[f"(f) Fixed same-signal (val-tuned; {format_weights(w_tuned)})"] = (
            recommend_fixed(test_df, seen, K, cf, cb, temporal, trending, w_tuned))

    rows = []
    _log("\n=== Amazon AMARS baselines (test set) ===")
    for name, recs in configs.items():
        m = _metrics_with_ci(recs, test_rel, K, n_items, n_boot=n_boot)
        rows.append({"system": name, **m})
        _log(
            f"{name} | NDCG@10={m['ndcg']:.4f} "
            f"[{m['ndcg_lo']:.4f},{m['ndcg_hi']:.4f}] | "
            f"Prec={m['precision']:.4f} Rec={m['recall']:.4f} Cov={m['coverage']:.4f}"
        )

    csv_path = AMARS_OUTPUT_DIR / "thesis_results_with_ci.csv"
    fieldnames = [
        "system", "precision", "precision_lo", "precision_hi",
        "recall", "recall_lo", "recall_hi",
        "ndcg", "ndcg_lo", "ndcg_hi",
        "coverage", "n_users_evaluated", "val_tuned_w_cf",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            row_out = {k: row.get(k, "") for k in fieldnames}
            if "val-tuned" in row["system"]:
                row_out["val_tuned_w_cf"] = best_w
            writer.writerow(row_out)
    _log(f"Saved → {csv_path}")

    _log("\n=== User segmentation (RQ4) ===")
    segment_rows = run_user_segmentation(
        train_df, test_df, test_rel,
        recs_amars, recs_cf, recs_hybrid,
        fusion, cf, cb, temporal, k=K,
    )
    seg_csv = AMARS_OUTPUT_DIR / "thesis_segmentation.csv"
    seg_fields = list(segment_rows[0].keys()) if segment_rows else ["segment"]
    with open(seg_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=seg_fields)
        writer.writeheader()
        writer.writerows(segment_rows)
    _log(f"Saved → {seg_csv}")

    coef_csv = AMARS_OUTPUT_DIR / "thesis_fusion_coefficients.csv"
    _export_fusion_coefficients(fusion, coef_csv)
    _log(f"Saved → {coef_csv}")

    report_path = AMARS_OUTPUT_DIR / "thesis_evaluation_report.md"
    write_thesis_report(
        report_path,
        rows,
        segment_rows,
        best_w_cf=best_w,
        val_ndcg_tuned=val_ndcg,
        fusion_agent=fusion,
        meta={
            "k": K,
            "relevance_threshold": RELEVANCE_THRESHOLD,
            "n_items": n_items,
            "train_size": len(bundle["train"]),
            "val_size": len(bundle["val"]),
            "test_size": len(test_df),
            "n_boot": n_boot,
            "fusion_blend_mode": FUSION_BLEND_MODE,
            "fusion_train_accuracy": f"{fusion_train_accuracy:.3f}",
            "dataset": "Amazon Video Games",
            "content": "light category + brand multi-hot (not Tag Genome)",
            "quick": quick,
        },
        log_lines=log_lines,
    )
    _log(f"Saved → {report_path}")
    return {"rows": rows, "report_path": report_path}


def main(argv=None):
    p = argparse.ArgumentParser(description="AMARS on Amazon Video Games")
    p.add_argument("--quick", action="store_true", help="Evaluate 2000 test users only")
    p.add_argument("--n-boot", type=int, default=N_BOOTSTRAP)
    args = p.parse_args(argv)
    run_amazon_amars(n_boot=args.n_boot, quick=args.quick)


if __name__ == "__main__":
    main()
