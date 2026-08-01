"""
Standalone evaluation for NCF, LightFM, and MultVAE.

Does **not** import or call evaluation.ablation / thesis_baselines runners.
Reuses only shared data loading, preprocessing, and metric helpers.

Usage (from repo root):
    pip install -r external_baselines/requirements.txt
    python -m external_baselines.evaluate
    python -m external_baselines.evaluate --models ncf lightfm
    python -m external_baselines.evaluate --quick   # fewer epochs / users
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Ensure repo root is on sys.path when run as a script
_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from config import K, RANDOM_SEED, RELEVANCE_THRESHOLD  # noqa: E402
from utils.data_loader import (  # noqa: E402
    load_ratings,
    load_movies,
    load_genome_scores,
    build_genome_matrix,
)
from utils.preprocessor import run_pipeline  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    build_relevance,
    evaluate,
    per_user_metrics,
    bootstrap_ci,
)

from external_baselines.config import (  # noqa: E402
    DEFAULT_MODELS,
    IMPLICIT_THRESHOLD,
    MAX_EVAL_USERS,
    N_BOOTSTRAP,
    OUTPUT_DIR,
    NCF_EPOCHS,
    LIGHTFM_EPOCHS,
    MULTVAE_EPOCHS,
)
from external_baselines.device import device_name  # noqa: E402
from external_baselines.report import (  # noqa: E402
    write_results_csv,
    write_comparison_report,
    load_amars_thesis_csv,
)


def _build_seen(train_df) -> dict:
    seen = {}
    for u, group in train_df.groupby("user_idx"):
        seen[int(u)] = set(group["item_idx"].to_numpy().tolist())
    return seen


def _recommend(test_users, agent, seen_items, k) -> dict:
    """Prefer batched recommend_many; fall back to per-user predict."""
    if hasattr(agent, "recommend_many"):
        return agent.recommend_many(test_users, seen_items, k)
    recs = {}
    for u in test_users:
        scores = agent.predict(int(u))
        seen = seen_items.get(int(u), set())
        if seen:
            scores = scores.copy()
            scores[list(seen)] = -np.inf
        recs[int(u)] = list(np.argsort(scores)[::-1][:k])
    return recs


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


def _select_test_users(test_df, max_users):
    users = test_df["user_idx"].unique()
    users = np.sort(users)
    if max_users is not None and max_users > 0:
        users = users[: int(max_users)]
    return users


def _fit_model(name: str, train_df, n_users, n_items, genome_matrix, quick: bool):
    name = name.lower()
    if name == "ncf":
        from external_baselines.models.ncf import NCFBaseline
        model = NCFBaseline(epochs=2 if quick else NCF_EPOCHS)
        model.fit(train_df, n_users, n_items)
        return "(e) NCF (NeuMF)", model
    if name == "lightfm":
        from external_baselines.models.lightfm_model import LightFMBaseline
        model = LightFMBaseline(epochs=3 if quick else LIGHTFM_EPOCHS)
        model.fit(train_df, n_users, n_items, genome_matrix=genome_matrix)
        return "(f) LightFM", model
    if name == "multvae":
        from external_baselines.models.multvae import MultVAEBaseline
        model = MultVAEBaseline(epochs=5 if quick else MULTVAE_EPOCHS)
        model.fit(train_df, n_users, n_items)
        return "(g) MultVAE", model
    raise ValueError(f"Unknown model: {name}. Choose from {DEFAULT_MODELS}")


def run_external_baselines(
    models: tuple[str, ...] = DEFAULT_MODELS,
    quick: bool = False,
    max_eval_users: int | None = MAX_EVAL_USERS,
    n_boot: int = N_BOOTSTRAP,
):
    np.random.seed(RANDOM_SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str):
        print(msg)
        log_lines.append(msg)

    if quick and max_eval_users is None:
        max_eval_users = 2000

    _log("=== External baselines (independent of AMARS ablation) ===")
    _log(f"Models: {', '.join(models)}")
    _log("Loading and preprocessing (shared utils; no AMARS agent fit) ...")

    ratings_raw = load_ratings()
    movies_raw = load_movies()
    bundle = run_pipeline(ratings_raw, movies_raw)
    genome_raw = load_genome_scores()
    genome_matrix, _ = build_genome_matrix(genome_raw, bundle["item_index"])

    train_df = bundle["train"]
    val_df = bundle["val"]
    test_df = bundle["test"]
    n_users, n_items = bundle["n_users"], bundle["n_items"]

    _log(f"Train/val/test: {len(train_df):,} / {len(val_df):,} / {len(test_df):,}")
    _log(f"Catalogue: {n_items:,} items | Users: {n_users:,}")

    seen = _build_seen(train_df)
    test_users = _select_test_users(test_df, max_eval_users)
    test_sub = test_df[test_df["user_idx"].isin(test_users)]
    test_rel = build_relevance(test_sub, threshold=RELEVANCE_THRESHOLD)
    _log(f"Evaluating {len(test_users):,} test users (max_eval_users={max_eval_users})")

    rows = []
    device_note = device_name()
    _log(f"Torch device: {device_note}")

    for name in models:
        _log(f"\nFitting {name} ...")
        label, agent = _fit_model(
            name, train_df, n_users, n_items, genome_matrix, quick=quick
        )
        agent_dev = getattr(agent, "device", None)
        if agent_dev is not None:
            _log(f"  {label} device: {agent_dev}")
        _log(f"Recommending top-{K} for {label} (batched) ...")
        recs = _recommend(test_users, agent, seen, K)
        m = _metrics_with_ci(recs, test_rel, K, n_items, n_boot=n_boot)
        rows.append({"system": label, **m})
        _log(
            f"{label} | NDCG@{K}={m['ndcg']:.4f} "
            f"[{m['ndcg_lo']:.4f},{m['ndcg_hi']:.4f}] | "
            f"Prec={m['precision']:.4f} Rec={m['recall']:.4f} "
            f"Cov={m['coverage']:.4f}"
        )

    csv_path = OUTPUT_DIR / "external_baseline_results.csv"
    write_results_csv(csv_path, rows)
    _log(f"Saved → {csv_path}")

    amars_csv = _REPO / "outputs" / "thesis_results_with_ci.csv"
    amars_rows = load_amars_thesis_csv(amars_csv)
    if amars_rows:
        _log(f"Loaded AMARS thesis results for comparison ← {amars_csv}")
    else:
        _log(
            f"AMARS thesis CSV not found at {amars_csv}; "
            "report will contain external baselines only."
        )

    report_path = OUTPUT_DIR / "external_baselines_vs_amars.md"
    write_comparison_report(
        report_path,
        rows,
        amars_rows,
        meta={
            "k": K,
            "relevance_threshold": RELEVANCE_THRESHOLD,
            "implicit_threshold": IMPLICIT_THRESHOLD,
            "n_items": n_items,
            "train_size": len(train_df),
            "val_size": len(val_df),
            "test_size": len(test_df),
            "n_boot": n_boot,
            "models": list(models),
            "device": device_note,
            "max_eval_users": max_eval_users if max_eval_users else "all",
            "amars_csv": str(amars_csv),
            "csv_path": str(csv_path),
            "quick": quick,
        },
        log_lines=log_lines,
    )
    _log(f"Saved → {report_path}")
    return {"rows": rows, "report_path": report_path, "csv_path": csv_path}


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Run NCF / LightFM / MultVAE baselines (separate from AMARS ablation)."
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        choices=["ncf", "lightfm", "multvae"],
        help="Which baselines to train and evaluate.",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="Fewer epochs and evaluate 2000 users (smoke test).",
    )
    p.add_argument(
        "--max-eval-users",
        type=int,
        default=None,
        help="Cap number of test users (default: all, or 2000 with --quick).",
    )
    p.add_argument(
        "--n-boot",
        type=int,
        default=N_BOOTSTRAP,
        help="Bootstrap resamples for CIs.",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    run_external_baselines(
        models=tuple(args.models),
        quick=args.quick,
        max_eval_users=args.max_eval_users,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()
