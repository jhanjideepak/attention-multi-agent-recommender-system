"""
utils/data_loader.py
────────────────────
Raw MovieLens 20M loading utilities.
Reads CSVs into DataFrames; no filtering or encoding applied here —
that is the preprocessor's job.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from config import (
    RATINGS_FILE, MOVIES_FILE, TAGS_FILE,
    GENOME_SCORES_FILE, GENOME_TAGS_FILE,
)


def load_ratings(filepath=RATINGS_FILE) -> pd.DataFrame:
    """
    Load ratings.csv.
 
    Returns
    -------
    DataFrame with columns: userId, movieId, rating, timestamp
    """
    print(f"Loading ratings from {filepath} ...")
    df = pd.read_csv(filepath, dtype={"userId": int, "movieId": int,
                                       "rating": float})
    # Handle both Unix integer timestamps and datetime strings
    if df["timestamp"].dtype == object:
        df["timestamp"] = pd.to_datetime(df["timestamp"]).astype("int64") // 10**9
    else:
        df["timestamp"] = df["timestamp"].astype(int)
    print(f"  {len(df):,} ratings | {df['userId'].nunique():,} users | "
          f"{df['movieId'].nunique():,} movies")
    return df


def load_movies(filepath=MOVIES_FILE) -> pd.DataFrame:
    """
    Load movies.csv.

    Returns
    -------
    DataFrame with columns: movieId, title, genres
    genres is a pipe-separated string, e.g. 'Action|Comedy'
    """
    df = pd.read_csv(filepath)
    return df


def load_tags(filepath=TAGS_FILE) -> pd.DataFrame:
    """
    Load tags.csv (free-text user tags).

    Returns
    -------
    DataFrame with columns: userId, movieId, tag, timestamp
    """
    df = pd.read_csv(filepath)
    return df


def load_genome_scores(filepath=GENOME_SCORES_FILE) -> pd.DataFrame:
    """
    Load genome-scores.csv.
    Large file (~600 MB); use chunked reading if memory is tight.

    Returns
    -------
    DataFrame with columns: movieId, tagId, relevance
    """
    print(f"Loading Tag Genome scores from {filepath} ...")
    df = pd.read_csv(filepath, dtype={"movieId": int, "tagId": int,
                                       "relevance": float})
    print(f"  {len(df):,} rows | {df['movieId'].nunique():,} movies | "
          f"{df['tagId'].nunique():,} tags")
    return df


def load_genome_tags(filepath=GENOME_TAGS_FILE) -> pd.DataFrame:
    """
    Load genome-tags.csv (tag ID → tag description).

    Returns
    -------
    DataFrame with columns: tagId, tag
    """
    return pd.read_csv(filepath)


def build_genome_matrix(genome_scores: pd.DataFrame,
                         movie_index: dict) -> np.ndarray:
    """
    Pivot genome_scores into a dense (n_movies x n_tags) numpy matrix,
    aligned to the provided movie_index mapping {movieId -> row_idx}.

    Parameters
    ----------
    genome_scores : DataFrame  (movieId, tagId, relevance)
    movie_index   : dict       {movieId: int row index}

    Returns
    -------
    np.ndarray shape (n_movies, n_tags), L2-normalised per row
    """
    n_movies = len(movie_index)
    n_tags   = genome_scores["tagId"].nunique()
    tag_ids  = sorted(genome_scores["tagId"].unique())
    tag_index = {tid: i for i, tid in enumerate(tag_ids)}

    print(f"Building genome matrix ({n_movies} movies × {n_tags} tags) ...")
    G = np.zeros((n_movies, n_tags), dtype=np.float32)

    for row in genome_scores.itertuples(index=False):
        mid = row.movieId
        if mid in movie_index:
            G[movie_index[mid], tag_index[row.tagId]] = row.relevance

    # L2-normalise each row so cosine similarity = dot product
    norms = np.linalg.norm(G, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    G = G / norms

    print(f"  Genome matrix built: {G.shape}")
    return G, tag_index
