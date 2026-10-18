"""
agents/bpr_gate.py
───────────────────
Ranking-trained fusion gate, enabled with AMARS_GATE=bpr.

The MSE gate learns which component predicts star ratings best, but AMARS is
evaluated on top-K ranking. This gate is trained on ranking directly:

    logits = W · x_u + b            (x_u = standardised user features)
    w_u    = softmax(logits / T)    over [CF, CB, Temporal]
    s(u,i) = Σ_k w_u,k · norm(score_k(u,i))
    loss   = −log σ(s(u, liked) − s(u, unseen))       (BPR, Rendle et al. 2009)

Liked items are validation ratings ≥ RELEVANCE_THRESHOLD; unseen items are
items the user has not rated in train or validation. Component agents stay
frozen; only W and b are learned. The gate is linear so its coefficients can
be reported in the same table as the logistic gate.
"""

import numpy as np
import pandas as pd

from config import (
    RELEVANCE_THRESHOLD,
    RANDOM_SEED,
    BPR_PAIRS_PER_USER,
    BPR_EPOCHS,
    BPR_BATCH_SIZE,
    BPR_LR,
    BPR_WEIGHT_DECAY,
)
from utils.normaliser import minmax_normalise


class LinearGate:
    """
    Linear 3-way gate. Exposes classes_ / coef_ / intercept_ like the sklearn
    classifier so the existing coefficient export works unchanged.
    """

    def __init__(self, n_features: int, temperature: float, n_classes: int = 3):
        self.temperature = temperature
        self.classes_ = np.arange(n_classes)
        self.coef_ = np.zeros((n_classes, n_features), dtype=np.float64)
        self.intercept_ = np.zeros(n_classes, dtype=np.float64)

    def weights(self, X: np.ndarray) -> np.ndarray:
        """(n, n_features) standardised features → (n, 3) softmax weights."""
        z = (np.atleast_2d(X) @ self.coef_.T + self.intercept_) / self.temperature
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)


def _items_by_user(df: pd.DataFrame) -> dict:
    return {int(u): g.to_numpy() for u, g in df.groupby("user_idx")["item_idx"]}


def build_bpr_pairs(train_df, val_df, user_ids, cf_agent, cb_agent,
                    temporal_agent, n_items: int,
                    pairs_per_user: int = BPR_PAIRS_PER_USER,
                    seed: int = RANDOM_SEED):
    """
    Sample (liked, unseen) validation pairs and look up each component's
    per-user min-max normalised score for both items — the same scores
    FusionAgent.fuse blends at inference.

    Returns
    -------
    rows  : (P,) index into user_ids / the feature matrix
    s_pos : (P, 3) normalised [CF, CB, Temporal] scores of the liked item
    s_neg : (P, 3) same for the unseen item
    """
    rng = np.random.default_rng(seed)
    liked = _items_by_user(val_df[val_df["rating"] >= RELEVANCE_THRESHOLD])
    train_items = _items_by_user(train_df)
    val_items = _items_by_user(val_df)

    rows, s_pos, s_neg = [], [], []
    for row, u in enumerate(user_ids):
        pos_pool = liked.get(int(u))
        if pos_pool is None or len(pos_pool) == 0:
            continue
        seen = np.union1d(train_items.get(int(u), []), val_items.get(int(u), []))
        if len(seen) >= n_items:
            continue

        neg = np.empty(0, dtype=np.int64)
        while len(neg) < pairs_per_user:
            draw = rng.integers(0, n_items, size=2 * pairs_per_user)
            neg = np.concatenate([neg, draw[~np.isin(draw, seen)]])
        neg = neg[:pairs_per_user]
        pos = rng.choice(pos_pool, size=pairs_per_user, replace=True)

        S = np.stack([
            minmax_normalise(cf_agent.predict(u)),
            minmax_normalise(cb_agent.predict(u)),
            minmax_normalise(temporal_agent.predict(u)),
        ], axis=1)                                   # (n_items, 3)

        rows.append(np.full(pairs_per_user, row, dtype=np.int64))
        s_pos.append(S[pos])
        s_neg.append(S[neg])

    if not rows:
        raise ValueError("BPR gate: no validation users with liked items")
    return (np.concatenate(rows),
            np.concatenate(s_pos).astype(np.float64),
            np.concatenate(s_neg).astype(np.float64))


def train_bpr_gate(gate: LinearGate, X: np.ndarray, rows: np.ndarray,
                   s_pos: np.ndarray, s_neg: np.ndarray,
                   epochs: int = BPR_EPOCHS, batch_size: int = BPR_BATCH_SIZE,
                   lr: float = BPR_LR, weight_decay: float = BPR_WEIGHT_DECAY,
                   seed: int = RANDOM_SEED) -> float:
    """
    Mini-batch Adam on the BPR loss. Returns the final share of training pairs
    where the liked item outscores the unseen one.
    """
    rng = np.random.default_rng(seed)
    T = gate.temperature
    d = s_pos - s_neg                                # (P, 3)
    n = len(rows)
    W, b = gate.coef_, gate.intercept_
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(epochs):
        total = 0.0
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            x, dd = X[rows[idx]], d[idx]
            w = gate.weights(x)                      # (B, 3)
            diff = (w * dd).sum(axis=1)
            total += float(np.logaddexp(0.0, -diff).sum())

            # dL/d diff for L = mean(−log σ(diff)), then back through softmax(z / T)
            g_diff = (1.0 / (1.0 + np.exp(-diff)) - 1.0) / len(idx)
            g_w = g_diff[:, None] * dd
            g_z = w * (g_w - (w * g_w).sum(axis=1, keepdims=True)) / T
            gW = g_z.T @ x + weight_decay * W
            gb = g_z.sum(axis=0) + weight_decay * b

            t += 1
            for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= beta1
                m += (1 - beta1) * g
                v *= beta2
                v += (1 - beta2) * g * g
                p -= lr * (m / (1 - beta1 ** t)) / (np.sqrt(v / (1 - beta2 ** t)) + eps)

        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            print(f"  BPR gate epoch {epoch + 1}/{epochs}  loss={total / n:.4f}")

    final = (gate.weights(X[rows]) * d).sum(axis=1)
    return float((final > 0).mean())


def fit_bpr_gate(fusion, train_df, val_df, cf_agent, cb_agent,
                 temporal_agent, n_items: int):
    """Fit `fusion` (a FusionAgent) with the BPR gate in place of the classifier."""
    print("Building fusion gate feature matrix ...")
    X, user_ids = fusion.build_feature_matrix(
        train_df, cf_agent, cb_agent, temporal_agent)
    X_scaled = fusion.scaler.fit_transform(X)

    print("Sampling BPR (liked, unseen) validation pairs ...")
    rows, s_pos, s_neg = build_bpr_pairs(
        train_df, val_df, user_ids, cf_agent, cb_agent, temporal_agent, n_items)
    print(f"  {len(rows):,} pairs from {len(np.unique(rows)):,} users")

    gate = LinearGate(X_scaled.shape[1], temperature=fusion.temperature)
    print("Training BPR gate (components frozen) ...")
    pair_acc = train_bpr_gate(gate, X_scaled, rows, s_pos, s_neg)

    fusion.clf = gate
    fusion.is_fitted = True
    fusion.train_accuracy_ = pair_acc
    mean_w = gate.weights(X_scaled).mean(axis=0)
    print(f"BPR gate pair accuracy (liked > unseen): {pair_acc:.3f}")
    print(f"Mean raw gate weights  CF={mean_w[0]:.3f}  CB={mean_w[1]:.3f}  "
          f"Temporal={mean_w[2]:.3f}")
