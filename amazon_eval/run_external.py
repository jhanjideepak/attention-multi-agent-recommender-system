"""
NCF / LightFM / MultVAE on Amazon Video Games.

Reuses external_baselines model classes unchanged. LightFM receives the light
category matrix as item features (same slot as Tag Genome on MovieLens).

Outputs → outputs/amazon_videogames/external_baselines/
Does not modify MovieLens external baseline outputs.

Usage:
    python -m amazon_eval.run_external
    python -m amazon_eval.run_external --quick
    python -m amazon_eval.run_external --models lightfm multvae
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np

from config import K, RANDOM_SEED, RELEVANCE_THRESHOLD
from evaluation.metrics import build_relevance, evaluate, per_user_metrics, bootstrap_ci
from external_baselines.config import (
    DEFAULT_MODELS,
    NCF_EPOCHS,
    LIGHTFM_EPOCHS,
    MULTVAE_EPOCHS,
)
from external_baselines.device import device_name
from external_baselines.report import (
    write_results_csv,
    write_comparison_report,
    load_amars_thesis_csv,
)

from amazon_eval.config import EXTERNAL_OUTPUT_DIR, AMARS_OUTPUT_DIR, N_BOOTSTRAP
from amazon_eval.prepare import prepare_amazon


def _build_seen(train_df) -> dict:
    seen = {}
    for u, group in train_df.groupby("user_idx"):
        seen[int(u)] = set(group["item_idx"].to_numpy().tolist())
    return seen


def _recommend(test_users, agent, seen_items, k) -> dict:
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


def _fit_model(name, train_df, n_users, n_items, category_matrix, quick: bool):
    name = name.lower()
    if name == "ncf":
        from external_baselines.models.ncf import NCFBaseline
        model = NCFBaseline(epochs=2 if quick else NCF_EPOCHS)
        model.fit(train_df, n_users, n_items)
        return "(e) NCF (NeuMF)", model
    if name == "lightfm":
        from external_baselines.models.lightfm_model import LightFMBaseline
        model = LightFMBaseline(epochs=3 if quick else LIGHTFM_EPOCHS)
        # Pass light category matrix in the genome slot (no model code changes)
        model.fit(train_df, n_users, n_items, genome_matrix=category_matrix)
        return "(f) LightFM (category features)", model
    if name == "multvae":
        from external_baselines.models.multvae import MultVAEBaseline
        model = MultVAEBaseline(epochs=5 if quick else MULTVAE_EPOCHS)
        model.fit(train_df, n_users, n_items)
        return "(g) MultVAE", model
    raise ValueError(f"Unknown model: {name}")


def run_amazon_external(
    models: tuple[str, ...] = DEFAULT_MODELS,
    quick: bool = False,
    max_eval_users: int | None = None,
    n_boot: int = N_BOOTSTRAP,
):
    np.random.seed(RANDOM_SEED)
    EXTERNAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def _log(msg: str):
        print(msg)
        log_lines.append(msg)

    if quick and max_eval_users is None:
        max_eval_users = 2000

    _log("=== External baselines on Amazon Video Games ===")
    _log(f"Models: {', '.join(models)}")
    bundle, category_matrix, _ = prepare_amazon()

    train_df = bundle["train"]
    val_df = bundle["val"]
    test_df = bundle["test"]
    n_users, n_items = bundle["n_users"], bundle["n_items"]

    _log(f"Train/val/test: {len(train_df):,} / {len(val_df):,} / {len(test_df):,}")
    _log(f"Catalogue: {n_items:,} | category features: {category_matrix.shape[1]}")

    seen = _build_seen(train_df)
    users = np.sort(test_df["user_idx"].unique())
    if max_eval_users is not None and max_eval_users > 0:
        users = users[: int(max_eval_users)]
    test_sub = test_df[test_df["user_idx"].isin(users)]
    test_rel = build_relevance(test_sub, threshold=RELEVANCE_THRESHOLD)
    _log(f"Evaluating {len(users):,} test users | device={device_name()}")

    rows = []
    for name in models:
        _log(f"\nFitting {name} ...")
        label, agent = _fit_model(
            name, train_df, n_users, n_items, category_matrix, quick=quick
        )
        _log(f"Recommending top-{K} for {label} ...")
        recs = _recommend(users, agent, seen, K)
        m = _metrics_with_ci(recs, test_rel, K, n_items, n_boot=n_boot)
        rows.append({"system": label, **m})
        _log(
            f"{label} | NDCG@{K}={m['ndcg']:.4f} "
            f"[{m['ndcg_lo']:.4f},{m['ndcg_hi']:.4f}] | "
            f"Prec={m['precision']:.4f} Rec={m['recall']:.4f} "
            f"Cov={m['coverage']:.4f}"
        )

    csv_path = EXTERNAL_OUTPUT_DIR / "external_baseline_results.csv"
    write_results_csv(csv_path, rows)
    _log(f"Saved → {csv_path}")

    amars_csv = AMARS_OUTPUT_DIR / "thesis_results_with_ci.csv"
    amars_rows = load_amars_thesis_csv(amars_csv)
    report_path = EXTERNAL_OUTPUT_DIR / "external_baselines_vs_amars.md"
    write_comparison_report(
        report_path,
        rows,
        amars_rows,
        meta={
            "k": K,
            "relevance_threshold": RELEVANCE_THRESHOLD,
            "implicit_threshold": RELEVANCE_THRESHOLD,
            "n_items": n_items,
            "train_size": len(train_df),
            "val_size": len(val_df),
            "test_size": len(test_df),
            "n_boot": n_boot,
            "models": list(models),
            "device": device_name(),
            "max_eval_users": max_eval_users if max_eval_users else "all",
            "amars_csv": str(amars_csv),
            "csv_path": str(csv_path),
            "dataset": "Amazon Video Games",
            "content": "light category + brand",
            "quick": quick,
        },
        log_lines=log_lines,
    )
    _log(f"Saved → {report_path}")
    return {"rows": rows, "report_path": report_path}


def main(argv=None):
    p = argparse.ArgumentParser(description="External baselines on Amazon Video Games")
    p.add_argument(
        "--models", nargs="+", default=list(DEFAULT_MODELS),
        choices=["ncf", "lightfm", "multvae"],
    )
    p.add_argument("--quick", action="store_true")
    p.add_argument("--max-eval-users", type=int, default=None)
    p.add_argument("--n-boot", type=int, default=N_BOOTSTRAP)
    args = p.parse_args(argv)
    run_amazon_external(
        models=tuple(args.models),
        quick=args.quick,
        max_eval_users=args.max_eval_users,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()
