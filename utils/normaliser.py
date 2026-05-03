"""
utils/normaliser.py
────────────────────
Min-max normalisation of agent score arrays to [0, 1].
Applied per-user before score fusion so that agents with different score
ranges can be weighted on a common scale.
"""

import numpy as np


def minmax_normalise(scores: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Min-max normalise a 1-D score array to [0, 1].

    Parameters
    ----------
    scores : np.ndarray  shape (n_items,)
    eps    : float       small constant to avoid division by zero

    Returns
    -------
    np.ndarray  shape (n_items,), values in [0, 1]
    """
    s_min = scores.min()
    s_max = scores.max()
    if s_max - s_min < eps:
        return np.zeros_like(scores, dtype=np.float32)
    return ((scores - s_min) / (s_max - s_min)).astype(np.float32)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    Compute softmax with optional temperature sharpening.
    Lower temperature → sharper (more decisive) weights.

    Parameters
    ----------
    logits      : np.ndarray  shape (n,)
    temperature : float       sharpening factor (default 1.0 = standard softmax)
    """
    logits = np.array(logits, dtype=np.float64) / temperature
    logits -= logits.max()           # numerical stability
    exp_l = np.exp(logits)
    return (exp_l / exp_l.sum()).astype(np.float32)
