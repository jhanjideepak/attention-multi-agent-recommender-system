"""
evaluation/thesis_report.py
───────────────────────────
Write thesis evaluation results (baselines, segmentation, fusion coefficients) to Markdown.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _fmt_ci(mean: float, lo: float, hi: float, digits: int = 4) -> str:
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def _md_table(headers: List[str], rows: List[List[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def fusion_coefficient_table(fusion_agent) -> str:
    feature_names = [
        "log1p_n_ratings", "mean_rating", "std_rating",
        "cf_confidence", "cb_confidence", "recency_score", "cf_cb_ratio",
    ]
    class_names = {0: "CF", 1: "CB", 2: "Temporal"}
    headers = ["class"] + feature_names
    rows = []
    for i, c in enumerate(fusion_agent.clf.classes_):
        cls = class_names.get(int(c), str(c))
        rows.append([cls] + [f"{v:.4f}" for v in fusion_agent.clf.coef_[i]])
    table = _md_table(headers, rows)
    intercepts = {
        class_names.get(int(c), str(c)): float(fusion_agent.clf.intercept_[i])
        for i, c in enumerate(fusion_agent.clf.classes_)
    }
    intercept_str = ", ".join(f"{k}={v:.4f}" for k, v in intercepts.items())
    return table + f"\n\n**Intercepts:** {intercept_str}"


def write_thesis_report(
    output_path: Path,
    baseline_rows: List[dict],
    segment_rows: List[dict],
    *,
    best_w_cf: float,
    val_ndcg_tuned: float,
    fusion_agent,
    meta: Optional[Dict[str, Any]] = None,
    log_lines: Optional[List[str]] = None,
) -> Path:
    """Build Markdown report for RQ1, RQ3, RQ4."""
    meta = meta or {}
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    amars = next(r for r in baseline_rows if r["system"] == "Full AMARS")
    hybrid_c = next(r for r in baseline_rows if "0.5/0.5" in r["system"])
    hybrid_d = next(
        (r for r in baseline_rows if "val-tuned" in r["system"]), hybrid_c)
    best_hybrid = hybrid_d if hybrid_d["ndcg"] >= hybrid_c["ndcg"] else hybrid_c
    delta = amars["ndcg"] - best_hybrid["ndcg"]
    direction = "improvement" if delta >= 0 else "decrease"

    bl_headers = ["System", "Prec@10", "Rec@10", "NDCG@10", "Coverage", "Users"]
    bl_table_rows = []
    for r in baseline_rows:
        bl_table_rows.append([
            r["system"],
            _fmt_ci(r["precision"], r["precision_lo"], r["precision_hi"]),
            _fmt_ci(r["recall"], r["recall_lo"], r["recall_hi"]),
            _fmt_ci(r["ndcg"], r["ndcg_lo"], r["ndcg_hi"]),
            f"{r['coverage']:.4f}",
            str(r["n_users_evaluated"]),
        ])

    seg_headers = [
        "Segment", "N users", "Mean train ratings",
        "NDCG AMARS", "NDCG CF", "NDCG 0.5/0.5",
        "W_CF", "W_CB", "W_Temp", "W_Trend",
    ]
    seg_table_rows = []
    for s in segment_rows:
        seg_table_rows.append([
            s["segment"],
            str(s.get("n_users", 0)),
            f"{s.get('mean_n_train', 0):.1f}",
            f"{s.get('ndcg_amars', 0):.4f}",
            f"{s.get('ndcg_cf_only', 0):.4f}",
            f"{s.get('ndcg_hybrid_0505', 0):.4f}",
            f"{s.get('mean_weight_cf', 0):.4f}",
            f"{s.get('mean_weight_cb', 0):.4f}",
            f"{s.get('mean_weight_temporal', 0):.4f}",
            f"{s.get('mean_weight_trending', 0):.4f}",
        ])

    parts = [
        "# AMARS Thesis Evaluation Report",
        "",
        f"**Generated:** {now}  ",
        f"**Script:** `evaluation/thesis_baselines.py`  ",
        f"**K:** {meta.get('k', 10)} | **Relevance threshold:** ≥ {meta.get('relevance_threshold', 4.0)}",
        "",
        "---",
        "",
        "## RQ1 — Does AMARS outperform fixed hybrid baselines?",
        "",
        f"> AMARS achieved NDCG@10 of **{amars['ndcg']:.4f}**, "
        f"an **{direction} of {abs(delta):.4f}** ({abs(delta)/max(best_hybrid['ndcg'], 1e-9)*100:.2f}% relative) "
        f"compared to the best fixed-weight hybrid in this run "
        f"({best_hybrid['system']}, NDCG@10 = **{best_hybrid['ndcg']:.4f}**).",
        "",
        "**Validation-tuned blend (baseline d):** "
        f"w_cf = **{best_w_cf:.2f}**, validation NDCG@10 = **{val_ndcg_tuned:.4f}**.",
        "",
        "### Table 5.1 — Test-set metrics (95% bootstrap CI on per-user means)",
        "",
        _md_table(bl_headers, bl_table_rows),
        "",
        "---",
        "",
        "## RQ3 — Meta-learner feature coefficients (standardised)",
        "",
        f"**In-sample training accuracy:** {meta.get('fusion_train_accuracy', 'N/A')}",
        "",
        fusion_coefficient_table(fusion_agent),
        "",
        "---",
        "",
        "## RQ4 — User segmentation by train rating count",
        "",
        "Buckets: sparse (5–20), medium (21–100), dense (>100). "
        "All users have ≥5 train ratings after preprocessing.",
        "",
        _md_table(seg_headers, seg_table_rows),
        "",
        "### Per-segment notes",
        "",
    ]

    for s in segment_rows:
        if s.get("n_users", 0) == 0:
            continue
        seg = s["segment"]
        beats_cf = s["ndcg_amars"] > s["ndcg_cf_only"]
        beats_hy = s["ndcg_amars"] > s["ndcg_hybrid_0505"]
        parts.append(
            f"- **{seg}** ({s['n_users']:,} users): AMARS vs CF-only: "
            f"{'AMARS higher' if beats_cf else 'CF-only higher or equal'}; "
            f"AMARS vs 0.5/0.5: {'AMARS higher' if beats_hy else '0.5/0.5 higher or equal'}; "
            f"mean weights CF={s['mean_weight_cf']:.2f}, CB={s['mean_weight_cb']:.2f}."
        )

    parts.extend([
        "",
        "---",
        "",
        "## Run metadata",
        "",
        f"- Filtered catalogue: {meta.get('n_items', '—')} items",
        f"- Train / val / test ratings: {meta.get('train_size', '—')} / "
        f"{meta.get('val_size', '—')} / {meta.get('test_size', '—')}",
        f"- Bootstrap resamples: {meta.get('n_boot', 1000)}",
        f"- Fusion blend mode: `{meta.get('fusion_blend_mode', '—')}`",
        "",
        "## Output files",
        "",
        "- `outputs/thesis_results_with_ci.csv`",
        "- `outputs/thesis_segmentation.csv`",
        "- `outputs/thesis_fusion_coefficients.csv`",
        "- `outputs/thesis_evaluation_report.md`",
        "",
    ])

    if log_lines:
        parts.extend([
            "---",
            "",
            "## Console log (summary)",
            "",
            "```",
            *log_lines,
            "```",
            "",
        ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts), encoding="utf-8")
    return output_path
