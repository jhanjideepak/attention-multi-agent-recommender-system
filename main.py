"""
main.py — AMARS full pipeline entry point
──────────────────────────────────────────
Runs every step in order:
    1. Load raw MovieLens 20M data
    2. Preprocess (filter → encode → bias → split)
    3. Build Tag Genome matrix
    4. Fit all six agents
    5. Evaluate on test set
    6. Run ablation study
    7. Print sample explanations

Run:
    python main.py
"""

import numpy as np
import pickle
import time
from pathlib import Path

from config import (
    DATA_PROCESSED, OUTPUTS_DIR,
    K, RELEVANCE_THRESHOLD, RANDOM_SEED,
)
from utils.data_loader import (
    load_ratings, load_movies, load_tags,
    load_genome_scores, load_genome_tags, build_genome_matrix,
)
from utils.preprocessor import run_pipeline
from agents import (
    CFAgent, CBAgent, TemporalAgent, TrendingAgent,
    FusionAgent, ExplanationAgent,
)
from evaluation.metrics import build_relevance, evaluate, print_results
from evaluation.ablation import run_ablation


def main():
    np.random.seed(RANDOM_SEED)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # ──────────────────────────────────────────────────────────
    # 1. Load raw data
    # ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 1: Loading MovieLens 20M data")
    print("="*60)
    ratings_raw = load_ratings()
    movies_raw  = load_movies()
    genome_raw  = load_genome_scores()
    genome_tags = load_genome_tags()
    tag_labels  = genome_tags["tag"].tolist()

    # ──────────────────────────────────────────────────────────
    # 2. Preprocess
    # ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 2: Preprocessing")
    print("="*60)
    bundle = run_pipeline(ratings_raw, movies_raw)

    train_df    = bundle["train"]
    val_df      = bundle["val"]
    test_df     = bundle["test"]
    user_index  = bundle["user_index"]
    item_index  = bundle["item_index"]
    mu          = bundle["mu"]
    user_bias   = bundle["user_bias"]
    item_bias   = bundle["item_bias"]
    genre_matrix = bundle["genre_matrix"]
    genre_names  = bundle["genre_names"]
    n_users     = bundle["n_users"]
    n_items     = bundle["n_items"]

    # ──────────────────────────────────────────────────────────
    # 3. Build Tag Genome matrix
    # ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 3: Building Tag Genome matrix")
    print("="*60)
    genome_matrix, tag_index = build_genome_matrix(genome_raw, item_index)

    # ──────────────────────────────────────────────────────────
    # 4. Fit agents
    # ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 4: Fitting agents")
    print("="*60)

    print("\n-- CF Agent --")
    cf_agent = CFAgent()
    cf_agent.fit(train_df, n_users, n_items, mu, user_bias, item_bias)

    print("\n-- CB Agent --")
    cb_agent = CBAgent()
    cb_agent.fit(train_df, genome_matrix, mu)

    print("\n-- Temporal Agent --")
    temporal_agent = TemporalAgent()
    temporal_agent.fit(train_df, n_users, n_items, mu, user_bias, item_bias)

    print("\n-- Trending Agent --")
    trending_agent = TrendingAgent()
    trending_agent.fit(train_df, n_items, genre_matrix)

    print("\n-- Attention Fusion Agent --")
    fusion_agent = FusionAgent()
    fusion_agent.fit(train_df, val_df, cf_agent, cb_agent, temporal_agent, n_items)

    print("\n-- Explanation Agent --")
    explanation_agent = ExplanationAgent(tag_labels=tag_labels, genre_names=genre_names)

    # ──────────────────────────────────────────────────────────
    # 5. Evaluate full system
    # ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 5: Evaluating full AMARS system")
    print("="*60)

    relevance = build_relevance(test_df, threshold=RELEVANCE_THRESHOLD)
    seen_items = {u: set(g["item_idx"].values)
                  for u, g in train_df.groupby("user_idx")}

    recommendations = {}
    test_users = test_df["user_idx"].unique()
    print(f"Generating recommendations for {len(test_users):,} users ...")

    for u in test_users:
        fused = fusion_agent.fuse(u, train_df, cf_agent, cb_agent,
                                   temporal_agent, trending_agent)
        seen  = seen_items.get(u, set())
        fused[list(seen)] = -np.inf
        recommendations[u] = list(np.argsort(fused)[::-1][:K])

    results = evaluate(recommendations, relevance, k=K, n_items=n_items)
    print_results(results, "Full AMARS")

    # ──────────────────────────────────────────────────────────
    # 6. Ablation study
    # ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 6: Ablation Study")
    print("="*60)
    ablation_results = run_ablation(
        test_df, train_df,
        cf_agent, cb_agent, temporal_agent, trending_agent, fusion_agent,
        n_items=n_items, k=K,
    )

    # ──────────────────────────────────────────────────────────
    # 7. Sample explanations
    # ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 7: Sample Explanations")
    print("="*60)

    # Build reverse item index for titles
    item_enc    = bundle["item_enc"]
    movie_lookup = movies_raw.set_index("movieId")["title"].to_dict()
    item_id_to_title = {
        idx: movie_lookup.get(item_enc.classes_[idx], f"Movie {idx}")
        for idx in range(n_items)
    }

    sample_users = list(recommendations.keys())[:3]
    for u in sample_users:
        w = fusion_agent.get_weights(
            u, train_df, cf_agent, cb_agent,
            temporal_agent=temporal_agent)
        print(f"\nUser {u}  weights → "
              f"CF: {w['cf']:.2f} | CB: {w['cb']:.2f} | "
              f"Temporal: {w['temporal']:.2f} | Trending: {w['trending']:.2f}")

        top_items = recommendations[u][:3]
        explanations = explanation_agent.explain_batch(
            u, top_items, w, cb_agent, trending_agent,
            item_id_to_title=item_id_to_title)
        for exp in explanations:
            print(f"  [{exp['title']}]")
            print(f"    {exp['explanation']}")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Pipeline complete in {elapsed:.1f}s")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
