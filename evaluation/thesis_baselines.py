"""
evaluation/thesis_baselines.py
──────────────────────────────
Thesis evaluation: baselines (a–d) + Full AMARS with bootstrap CIs,
user segmentation (RQ4), and Markdown report for RQ1/RQ3/RQ4.

Run (full pipeline, ~hours on MovieLens 20M):
    python -m evaluation.thesis_baselines
    # or: python evaluation/thesis_baselines.py
"""

import csv
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import numpy as np

from config import (
    K, RANDOM_SEED, RELEVANCE_THRESHOLD, FUSION_BLEND_MODE,
    FUSION_GATE, FUSION_BPR_FLOORS, GATE_RUN_NAME, FUSION_FAST_LOOKUP,
    GEORGE_P2,
)
from utils.data_loader import (
    load_ratings, load_movies, load_genome_scores, build_genome_matrix,
)
from utils.preprocessor import run_pipeline
from agents import CFAgent, CBAgent, TemporalAgent, TrendingAgent, FusionAgent
from evaluation.metrics import build_relevance, evaluate, per_user_metrics, bootstrap_ci
from evaluation.ablation import (
    _build_seen, _recommend_single, _recommend_equal_blend, _recommend_fused,
)
from evaluation.user_segmentation import run_user_segmentation
from evaluation.thesis_report import write_thesis_report
from utils.normaliser import minmax_normalise

# Repo-local outputs (same folder as ablation_results.csv)
THESIS_OUTPUTS = _root / "outputs"
if GATE_RUN_NAME:
    THESIS_OUTPUTS = THESIS_OUTPUTS / GATE_RUN_NAME
if GEORGE_P2:
    THESIS_OUTPUTS = THESIS_OUTPUTS / "george_p2"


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
            val_df, cf_agent, cb_agent, seen_items, k, w_cf=float(w))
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


def run_thesis_evaluation(n_boot: int = 1000):
    np.random.seed(RANDOM_SEED)
    THESIS_OUTPUTS.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str):
        print(msg)
        log_lines.append(msg)

    gate_extra = ""
    if FUSION_GATE == "bpr":
        gate_extra = f" (CF/CB floors {'on' if FUSION_BPR_FLOORS else 'off'})"
    elif FUSION_GATE == "ndcg":
        gate_extra = " (labels = best validation NDCG@K)"
    _log(f"Fusion gate: {FUSION_GATE}{gate_extra}")
    _log(f"Fast user lookup (AMARS_FAST): {'on' if FUSION_FAST_LOOKUP else 'off'}")
    _log(f"George Point 2 (fixed same-signal blends): {'on' if GEORGE_P2 else 'off'}")
    _log(f"Outputs → {THESIS_OUTPUTS}")
    _log("Loading and preprocessing ...")
    ratings_raw = load_ratings()
    movies_raw = load_movies()
    bundle = run_pipeline(ratings_raw, movies_raw)
    genome_raw = load_genome_scores()
    genome_matrix, _ = build_genome_matrix(genome_raw, bundle["item_index"])

    train_df = bundle["train"]
    val_df = bundle["val"]
    test_df = bundle["test"]
    n_users, n_items = bundle["n_users"], bundle["n_items"]
    mu = bundle["mu"]

    _log(f"Train/val/test: {len(train_df):,} / {len(val_df):,} / {len(test_df):,}")
    _log(f"Catalogue: {n_items:,} items")

    _log("Fitting agents ...")
    cf = CFAgent()
    cf.fit(train_df, n_users, n_items, mu, bundle["user_bias"], bundle["item_bias"])
    cb = CBAgent()
    cb.fit(train_df, genome_matrix, mu)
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
        test_df, train_df, fusion, cf, cb, temporal, trending, seen, n_items, K)

    configs = {
        "(a) CF only": recs_cf,
        "(b) CB only": _recommend_single(test_df, cb, seen, n_items, K),
        "(c) CF+CB 0.5/0.5": recs_hybrid,
        f"(d) CF+CB val-tuned (w_cf={best_w:.2f})": _recommend_weighted_blend(
            test_df, cf, cb, seen, K, w_cf=best_w),
        "Full AMARS": recs_amars,
    }

    if GEORGE_P2:
        from evaluation.george_point2 import (
            mean_effective_weights, tune_fixed_weights, recommend_fixed,
            format_weights,
        )
        _log("\n=== George Point 2: fixed blends with same signals as Full AMARS ===")
        users_for_mean = np.sort(train_df["user_idx"].unique())
        # subsample for speed on MovieLens; mean is stable with tens of thousands
        if len(users_for_mean) > 20000:
            rng = np.random.default_rng(RANDOM_SEED)
            users_for_mean = np.sort(
                rng.choice(users_for_mean, size=20000, replace=False))
        w_mean = mean_effective_weights(
            fusion, users_for_mean, train_df, cf, cb, temporal)
        _log(f"  (e) mean AMARS weights ({len(users_for_mean):,} users): "
             f"{format_weights(w_mean)}")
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
    _log("\n=== Thesis baselines (test set) ===")
    for name, recs in configs.items():
        m = _metrics_with_ci(recs, test_rel, K, n_items, n_boot=n_boot)
        rows.append({"system": name, **m})
        line = (
            f"{name} | NDCG@10={m['ndcg']:.4f} [{m['ndcg_lo']:.4f},{m['ndcg_hi']:.4f}] | "
            f"Prec={m['precision']:.4f} Rec={m['recall']:.4f} Cov={m['coverage']:.4f}"
        )
        _log(line)

    csv_path = THESIS_OUTPUTS / "thesis_results_with_ci.csv"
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
    for s in segment_rows:
        if s["n_users"] == 0:
            _log(f"{s['segment']}: no users")
            continue
        _log(
            f"{s['segment']} (n={s['n_users']:,}) | "
            f"NDCG AMARS={s['ndcg_amars']:.4f} CF={s['ndcg_cf_only']:.4f} "
            f"0.5/0.5={s['ndcg_hybrid_0505']:.4f} | "
            f"weights CF={s['mean_weight_cf']:.2f} CB={s['mean_weight_cb']:.2f}"
        )

    seg_csv = THESIS_OUTPUTS / "thesis_segmentation.csv"
    seg_fields = list(segment_rows[0].keys()) if segment_rows else ["segment"]
    with open(seg_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=seg_fields)
        writer.writeheader()
        writer.writerows(segment_rows)
    _log(f"Saved → {seg_csv}")

    coef_csv = THESIS_OUTPUTS / "thesis_fusion_coefficients.csv"
    _export_fusion_coefficients(fusion, coef_csv)
    _log(f"Saved → {coef_csv}")

    report_path = THESIS_OUTPUTS / "thesis_evaluation_report.md"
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
            "train_size": len(train_df),
            "val_size": len(val_df),
            "test_size": len(test_df),
            "n_boot": n_boot,
            "fusion_blend_mode": FUSION_BLEND_MODE,
            "fusion_train_accuracy": f"{fusion_train_accuracy:.3f}",
        },
        log_lines=log_lines,
    )
    _log(f"Saved → {report_path}")

    return {
        "baseline_rows": rows,
        "segment_rows": segment_rows,
        "best_w_cf": best_w,
        "report_path": report_path,
    }


if __name__ == "__main__":
    run_thesis_evaluation()
