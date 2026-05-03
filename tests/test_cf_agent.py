"""
tests/test_cf_agent.py
Unit tests for CFAgent — run with: python -m pytest tests/
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import pytest
from agents.cf_agent import CFAgent


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def tiny_data():
    """Minimal synthetic rating data for fast unit tests."""
    np.random.seed(42)
    n_users, n_items, n_ratings = 50, 100, 500
    rows = np.random.randint(0, n_users, n_ratings)
    cols = np.random.randint(0, n_items, n_ratings)
    ratings = np.random.uniform(1, 5, n_ratings).round(1)

    df = pd.DataFrame({
        'user_idx': rows,
        'item_idx': cols,
        'rating':   ratings,
        'timestamp': np.random.randint(1_000_000, 2_000_000, n_ratings),
    }).drop_duplicates(subset=['user_idx', 'item_idx'])

    mu        = float(df['rating'].mean())
    user_bias = df.groupby('user_idx')['rating'].mean().sub(mu).to_dict()
    item_bias = {i: 0.0 for i in range(n_items)}

    return df, n_users, n_items, mu, user_bias, item_bias


# ─── Tests ───────────────────────────────────────────────────────────────────

def test_fit_runs(tiny_data):
    df, n_users, n_items, mu, ub, ib = tiny_data
    agent = CFAgent(n_factors=5)
    agent.fit(df, n_users, n_items, mu, ub, ib)
    assert agent.is_fitted
    assert agent.U.shape == (n_users, 5)
    assert agent.V.shape == (n_items, 5)


def test_predict_shape(tiny_data):
    df, n_users, n_items, mu, ub, ib = tiny_data
    agent = CFAgent(n_factors=5)
    agent.fit(df, n_users, n_items, mu, ub, ib)
    scores = agent.predict(0)
    assert scores.shape == (n_items,)


def test_predict_subset(tiny_data):
    df, n_users, n_items, mu, ub, ib = tiny_data
    agent = CFAgent(n_factors=5)
    agent.fit(df, n_users, n_items, mu, ub, ib)
    items = np.array([0, 5, 10])
    scores = agent.predict(0, items)
    assert scores.shape == (3,)


def test_top_k_excludes_seen(tiny_data):
    df, n_users, n_items, mu, ub, ib = tiny_data
    agent = CFAgent(n_factors=5)
    agent.fit(df, n_users, n_items, mu, ub, ib)
    seen = {0, 1, 2, 3, 4}
    top = agent.top_k(0, k=5, exclude_seen=seen)
    assert len(top) == 5
    assert not set(top).intersection(seen)


def test_confidence_positive(tiny_data):
    df, n_users, n_items, mu, ub, ib = tiny_data
    agent = CFAgent(n_factors=5)
    agent.fit(df, n_users, n_items, mu, ub, ib)
    conf = agent.confidence(0)
    assert conf >= 0.0


def test_predict_before_fit_raises():
    agent = CFAgent()
    with pytest.raises(AssertionError):
        agent.predict(0)
