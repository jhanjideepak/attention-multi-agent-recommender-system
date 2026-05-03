"""
tests/test_metrics.py
Unit tests for evaluation metrics.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
from evaluation.metrics import precision_at_k, recall_at_k, ndcg_at_k, evaluate, build_relevance
import pandas as pd


def test_precision_perfect():
    recs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    rel  = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
    assert precision_at_k(recs, rel, 10) == 1.0


def test_precision_zero():
    recs = [10, 11, 12]
    rel  = {0, 1, 2}
    assert precision_at_k(recs, rel, 3) == 0.0


def test_recall_perfect():
    recs = [0, 1, 2]
    rel  = {0, 1, 2}
    assert recall_at_k(recs, rel, 3) == 1.0


def test_recall_partial():
    recs = [0, 1, 99]
    rel  = {0, 1, 2, 3}
    assert recall_at_k(recs, rel, 3) == 0.5


def test_ndcg_perfect():
    recs = [0, 1, 2]
    rel  = {0, 1, 2}
    assert ndcg_at_k(recs, rel, 3) == pytest.approx(1.0, abs=1e-6)


def test_ndcg_empty_relevant():
    recs = [0, 1, 2]
    rel  = set()
    assert ndcg_at_k(recs, rel, 3) == 0.0


def test_evaluate_aggregate():
    recommendations = {0: [0, 1, 2], 1: [3, 4, 5]}
    relevance       = {0: {0, 1},    1: {3}}
    results = evaluate(recommendations, relevance, k=3, n_items=10)
    assert 'precision' in results
    assert 'recall'    in results
    assert 'ndcg'      in results
    assert 'coverage'  in results
    assert results['n_users_evaluated'] == 2


def test_build_relevance():
    df = pd.DataFrame({
        'user_idx': [0, 0, 1, 1],
        'item_idx': [10, 20, 30, 40],
        'rating':   [4.0, 3.0, 5.0, 2.0],
    })
    rel = build_relevance(df, threshold=4.0)
    assert rel[0] == {10}
    assert rel[1] == {30}
    assert 20 not in rel.get(0, set())
