"""
Multinomial Variational Autoencoder (Mult-VAE) baseline.

Liang et al., WWW 2018 — multinomial likelihood + partial KL annealing.
Trained on implicit user vectors (rating ≥ threshold). Independent of AMARS.

Uses MPS/CUDA when available and batched user scoring at recommendation time.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from external_baselines.config import (
    IMPLICIT_THRESHOLD,
    MULTVAE_ANNEAL_CAP,
    MULTVAE_BATCH_SIZE,
    MULTVAE_DROPOUT,
    MULTVAE_EPOCHS,
    MULTVAE_HIDDEN,
    MULTVAE_LATENT,
    MULTVAE_LR,
    MULTVAE_SCORE_USER_BATCH,
    MULTVAE_TOTAL_ANNEAL_STEPS,
    MULTVAE_WEIGHT_DECAY,
    RANDOM_SEED,
)
from external_baselines.device import pick_device


class _UserBagDataset(Dataset):
    def __init__(self, user_matrix: sp.csr_matrix):
        self.mat = user_matrix
        self.n_users = user_matrix.shape[0]

    def __len__(self):
        return self.n_users

    def __getitem__(self, idx):
        row = self.mat.getrow(idx).toarray().ravel().astype(np.float32)
        return torch.from_numpy(row)


class MultVAE(nn.Module):
    def __init__(self, n_items: int, hidden: int, latent: int, dropout: float):
        super().__init__()
        self.n_items = n_items
        self.dropout = nn.Dropout(dropout)
        self.enc_fc = nn.Linear(n_items, hidden)
        self.enc_mu = nn.Linear(hidden, latent)
        self.enc_logvar = nn.Linear(hidden, latent)
        self.dec = nn.Sequential(
            nn.Linear(latent, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_items),
        )

    def encode(self, x):
        h = torch.tanh(self.enc_fc(self.dropout(F.normalize(x, p=2, dim=1))))
        return self.enc_mu(h), self.enc_logvar(h)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        logits = self.dec(z)
        return logits, mu, logvar


def _vae_loss(logits, x, mu, logvar, beta: float):
    log_softmax = F.log_softmax(logits, dim=-1)
    recon = -torch.sum(log_softmax * x, dim=-1).mean()
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()
    return recon + beta * kld, recon, kld


class MultVAEBaseline:
    """Drop-in scorer: fit(train_df) / predict(user_idx) / recommend_many(...)."""

    def __init__(
        self,
        hidden: int = MULTVAE_HIDDEN,
        latent: int = MULTVAE_LATENT,
        epochs: int = MULTVAE_EPOCHS,
        batch_size: int = MULTVAE_BATCH_SIZE,
        lr: float = MULTVAE_LR,
        weight_decay: float = MULTVAE_WEIGHT_DECAY,
        anneal_cap: float = MULTVAE_ANNEAL_CAP,
        total_anneal_steps: int = MULTVAE_TOTAL_ANNEAL_STEPS,
        dropout: float = MULTVAE_DROPOUT,
        device: str | None = None,
    ):
        self.hidden = hidden
        self.latent = latent
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.anneal_cap = anneal_cap
        self.total_anneal_steps = total_anneal_steps
        self.dropout = dropout
        self.device = pick_device(device)
        self.model: MultVAE | None = None
        self.user_matrix: sp.csr_matrix | None = None
        self.n_users = 0
        self.n_items = 0
        self.is_fitted = False
        self._update_count = 0

    def fit(self, train_df, n_users: int, n_items: int):
        torch.manual_seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)
        self.n_users, self.n_items = n_users, n_items

        pos = train_df.loc[
            train_df["rating"] >= IMPLICIT_THRESHOLD, ["user_idx", "item_idx"]
        ]
        if len(pos) == 0:
            raise ValueError("MultVAE: no implicit positives in train_df")

        rows = pos["user_idx"].to_numpy(dtype=np.int32)
        cols = pos["item_idx"].to_numpy(dtype=np.int32)
        data = np.ones(len(rows), dtype=np.float32)
        self.user_matrix = sp.csr_matrix(
            (data, (rows, cols)), shape=(n_users, n_items), dtype=np.float32
        )

        active = np.unique(rows)
        active_mat = self.user_matrix[active]
        dataset = _UserBagDataset(active_mat)
        loader = DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True, num_workers=0
        )

        print(f"Training MultVAE on {self.device} ...")
        self.model = MultVAE(
            n_items, self.hidden, self.latent, self.dropout
        ).to(self.device)
        opt = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        self._update_count = 0
        self.model.train()
        for epoch in range(self.epochs):
            total = 0.0
            n_batches = 0
            beta = 0.0
            for batch in tqdm(
                loader, desc=f"MultVAE epoch {epoch + 1}/{self.epochs}", leave=False
            ):
                batch = batch.to(self.device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                logits, mu, logvar = self.model(batch)
                self._update_count += 1
                beta = min(
                    self.anneal_cap,
                    self._update_count / max(self.total_anneal_steps, 1),
                )
                loss, _, _ = _vae_loss(logits, batch, mu, logvar, beta)
                loss.backward()
                opt.step()
                total += float(loss.item())
                n_batches += 1
            print(
                f"  MultVAE epoch {epoch + 1}/{self.epochs}  "
                f"loss={total / max(n_batches, 1):.4f}  beta={beta:.3f}"
            )

        self.model.eval()
        self.is_fitted = True
        print(f"MultVAE fitted on {self.device}.")

    @torch.no_grad()
    def predict(self, user_idx: int, item_indices: np.ndarray | None = None) -> np.ndarray:
        assert self.is_fitted and self.model is not None and self.user_matrix is not None
        row = self.user_matrix.getrow(int(user_idx)).toarray().ravel().astype(np.float32)
        x = torch.from_numpy(row).unsqueeze(0).to(self.device)
        logits, _, _ = self.model(x)
        scores = logits.squeeze(0).detach().cpu().numpy().astype(np.float32)
        if item_indices is None:
            return scores
        return scores[np.asarray(item_indices, dtype=np.int64)]

    def recommend_many(self, user_ids, seen_items: dict, k: int) -> dict:
        """Batched top-k for many users."""
        assert self.is_fitted and self.model is not None and self.user_matrix is not None
        user_ids = np.asarray(list(user_ids), dtype=np.int64)
        recs = {}
        self.model.eval()
        with torch.no_grad():
            for start in tqdm(
                range(0, len(user_ids), MULTVAE_SCORE_USER_BATCH),
                desc="MultVAE recommend",
                leave=False,
            ):
                batch_u = user_ids[start:start + MULTVAE_SCORE_USER_BATCH]
                dense = self.user_matrix[batch_u].toarray().astype(np.float32)
                x = torch.from_numpy(dense).to(self.device)
                logits, _, _ = self.model(x)
                scores = logits.detach().cpu().numpy()
                for row, u in enumerate(batch_u):
                    s = scores[row]
                    seen = seen_items.get(int(u), set())
                    if seen:
                        s = s.copy()
                        s[list(seen)] = -np.inf
                    top = list(np.argpartition(-s, k)[:k])
                    recs[int(u)] = sorted(top, key=lambda i: -s[i])
        return recs

    def top_k(self, user_idx: int, k: int, exclude_seen: set | None = None) -> np.ndarray:
        scores = self.predict(user_idx)
        if exclude_seen:
            scores[list(exclude_seen)] = -np.inf
        return np.argsort(scores)[::-1][:k]
