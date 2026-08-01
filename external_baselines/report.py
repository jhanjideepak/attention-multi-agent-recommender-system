"""
Markdown / CSV writers for external baseline results.

Optionally embeds AMARS numbers from outputs/thesis_results_with_ci.csv
for side-by-side thesis comparison — without re-running AMARS ablation.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path


def write_results_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "system", "precision", "precision_lo", "precision_hi",
        "recall", "recall_lo", "recall_hi",
        "ndcg", "ndcg_lo", "ndcg_hi",
        "coverage", "n_users_evaluated",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def load_amars_thesis_csv(path: Path) -> list[dict]:
    """Load existing thesis baseline CSV if present (read-only)."""
    if not path.is_file():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _fmt_ci(mean, lo, hi, digits=4) -> str:
    try:
        return f"{float(mean):.{digits}f} [{float(lo):.{digits}f}, {float(hi):.{digits}f}]"
    except (TypeError, ValueError):
        return str(mean)


def write_comparison_report(
    path: Path,
    external_rows: list[dict],
    amars_rows: list[dict],
    meta: dict,
    log_lines: list[str] | None = None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    k = meta.get("k", 10)
    thr = meta.get("relevance_threshold", 4.0)

    lines = [
        "# External Baselines vs AMARS — Comparison Report",
        "",
        f"**Generated:** {now}  ",
        f"**Script:** `python -m external_baselines.evaluate`  ",
        f"**K:** {k} | **Relevance threshold:** ≥ {thr}",
        "",
        "> This run is **independent** of `evaluation/ablation.py` and "
        "`evaluation/thesis_baselines.py`. Existing AMARS ablation / thesis "
        "outputs are not modified.",
        "",
        "---",
        "",
        "## External baselines (this run)",
        "",
        f"| System | Prec@{k} | Rec@{k} | NDCG@{k} | Coverage | Users |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for r in external_rows:
        lines.append(
            f"| {r['system']} | "
            f"{_fmt_ci(r['precision'], r['precision_lo'], r['precision_hi'])} | "
            f"{_fmt_ci(r['recall'], r['recall_lo'], r['recall_hi'])} | "
            f"{_fmt_ci(r['ndcg'], r['ndcg_lo'], r['ndcg_hi'])} | "
            f"{float(r['coverage']):.4f} | {int(r['n_users_evaluated'])} |"
        )

    lines += ["", "---", "", "## AMARS thesis table (loaded if available)", ""]

    if amars_rows:
        lines += [
            f"Source: `{meta.get('amars_csv', 'outputs/thesis_results_with_ci.csv')}`",
            "",
            f"| System | Prec@{k} | Rec@{k} | NDCG@{k} | Coverage | Users |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for r in amars_rows:
            lines.append(
                f"| {r.get('system', '')} | "
                f"{_fmt_ci(r.get('precision'), r.get('precision_lo'), r.get('precision_hi'))} | "
                f"{_fmt_ci(r.get('recall'), r.get('recall_lo'), r.get('recall_hi'))} | "
                f"{_fmt_ci(r.get('ndcg'), r.get('ndcg_lo'), r.get('ndcg_hi'))} | "
                f"{float(r.get('coverage', 0) or 0):.4f} | "
                f"{int(float(r.get('n_users_evaluated', 0) or 0))} |"
            )
    else:
        lines += [
            "_No AMARS CSV found._ After running `python -m evaluation.thesis_baselines`, "
            "re-run this script to auto-merge a side-by-side table.",
        ]

    # Side-by-side NDCG summary when both exist
    if external_rows and amars_rows:
        lines += [
            "",
            "---",
            "",
            "## Side-by-side NDCG@K (for thesis writing)",
            "",
            "| System | Source | NDCG@K |",
            "| --- | --- | --- |",
        ]
        for r in amars_rows:
            lines.append(
                f"| {r.get('system', '')} | AMARS thesis | "
                f"{_fmt_ci(r.get('ndcg'), r.get('ndcg_lo'), r.get('ndcg_hi'))} |"
            )
        for r in external_rows:
            lines.append(
                f"| {r['system']} | External baselines | "
                f"{_fmt_ci(r['ndcg'], r['ndcg_lo'], r['ndcg_hi'])} |"
            )

        # Best of each family
        def _ndcg(row):
            try:
                return float(row["ndcg"])
            except (KeyError, TypeError, ValueError):
                return float("-inf")

        best_ext = max(external_rows, key=_ndcg)
        best_amars = max(amars_rows, key=_ndcg)
        delta = _ndcg(best_amars) - _ndcg(best_ext)
        lines += [
            "",
            f"**Best AMARS-table system:** {best_amars.get('system')} "
            f"(NDCG={_ndcg(best_amars):.4f})",
            "",
            f"**Best external baseline:** {best_ext['system']} "
            f"(NDCG={_ndcg(best_ext):.4f})",
            "",
            f"**ΔNDCG (best AMARS-table − best external):** {delta:+.4f}",
            "",
        ]

    lines += [
        "---",
        "",
        "## Run metadata",
        "",
        f"- Models: {', '.join(meta.get('models', []))}",
        f"- Train / val / test ratings: "
        f"{meta.get('train_size', '?')} / {meta.get('val_size', '?')} / "
        f"{meta.get('test_size', '?')}",
        f"- Catalogue items: {meta.get('n_items', '?')}",
        f"- Implicit train threshold: ≥ {meta.get('implicit_threshold', thr)}",
        f"- Device: {meta.get('device', 'n/a')}",
        f"- Max eval users: {meta.get('max_eval_users', 'all')}",
        f"- Bootstrap resamples: {meta.get('n_boot', '?')}",
        "",
        "## Output files",
        "",
        f"- `{meta.get('csv_path', 'outputs/external_baselines/external_baseline_results.csv')}`",
        f"- `{path}`",
        "",
    ]

    if log_lines:
        lines += [
            "---",
            "",
            "## Console log (summary)",
            "",
            "```",
            *log_lines,
            "```",
            "",
        ]

    path.write_text("\n".join(lines), encoding="utf-8")
