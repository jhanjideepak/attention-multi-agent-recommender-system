"""
Load Amazon Video Games JSON-lines into MovieLens-shaped DataFrames.

ratings columns: userId, movieId, rating, timestamp
movies  columns: movieId, title, genres   (genres = pipe-separated categories)

Does not modify utils/data_loader.py.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import pandas as pd

from amazon_eval.config import META_FILE, REVIEWS_FILE

_TAG_RE = re.compile(r"<[^>]+>")


def _clean_token(s: str) -> str:
    s = html.unescape(str(s))
    s = _TAG_RE.sub("", s)
    s = " ".join(s.split())
    return s.strip()


def _categories_to_genres(category) -> str:
    """Flatten Amazon category list → pipe-separated genres string."""
    if category is None:
        return "(no genres listed)"
    tokens = []
    if isinstance(category, list):
        for c in category:
            t = _clean_token(c)
            if t:
                tokens.append(t)
    elif isinstance(category, str):
        t = _clean_token(category)
        if t:
            tokens.append(t)
    return "|".join(tokens) if tokens else "(no genres listed)"


def load_amazon_reviews(path: Path | None = None) -> pd.DataFrame:
    path = Path(path or REVIEWS_FILE)
    if not path.is_file():
        raise FileNotFoundError(f"Amazon reviews not found: {path}")

    print(f"Loading Amazon reviews from {path} ...")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            uid = o.get("reviewerID")
            asin = o.get("asin")
            rating = o.get("overall")
            ts = o.get("unixReviewTime")
            if uid is None or asin is None or rating is None or ts is None:
                continue
            rows.append((uid, asin, float(rating), int(ts)))
            if i % 500_000 == 0:
                print(f"  … {i:,} lines read, {len(rows):,} kept")

    df = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    print(
        f"  {len(df):,} reviews | {df['userId'].nunique():,} users | "
        f"{df['movieId'].nunique():,} items"
    )
    return df


def load_amazon_meta(path: Path | None = None) -> dict:
    """Return {asin -> {title, brand, category, genres_str}}."""
    path = Path(path or META_FILE)
    if not path.is_file():
        raise FileNotFoundError(f"Amazon meta not found: {path}")

    print(f"Loading Amazon meta from {path} ...")
    meta = {}
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            asin = o.get("asin")
            if not asin:
                continue
            title = _clean_token(o.get("title") or asin)
            brand = _clean_token(o.get("brand") or "")
            category = o.get("category")
            genres = _categories_to_genres(category)
            meta[asin] = {
                "title": title,
                "brand": brand,
                "category": category,
                "genres": genres,
            }
            if i % 50_000 == 0:
                print(f"  … {i:,} meta lines, {len(meta):,} products")
    print(f"  {len(meta):,} products with metadata")
    return meta


def build_movies_table(ratings: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """
    Build MovieLens-style movies DataFrame for items appearing in ratings.
    genres = pipe-separated Amazon categories (for TrendingAgent).
    """
    asins = ratings["movieId"].unique()
    rows = []
    missing = 0
    for asin in asins:
        m = meta.get(asin)
        if m is None:
            missing += 1
            rows.append((asin, str(asin), "(no genres listed)", ""))
        else:
            rows.append((asin, m["title"], m["genres"], m["brand"]))
    movies = pd.DataFrame(rows, columns=["movieId", "title", "genres", "brand"])
    print(
        f"Movies table: {len(movies):,} items "
        f"({missing:,} without meta → stub genres)"
    )
    return movies


def load_amazon_bundle():
    """
    Load reviews + meta and return ratings_raw, movies_raw, meta_dict.
    Ready for utils.preprocessor.run_pipeline(ratings, movies).
    """
    ratings = load_amazon_reviews()
    meta = load_amazon_meta()
    movies = build_movies_table(ratings, meta)
    return {"ratings": ratings, "movies": movies, "meta": meta}
