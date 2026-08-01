"""
Neural Collaborative Filtering (NeuMF) baseline.

He et al., WWW 2017 — GMF + MLP fusion.
Trained with pointwise BCE on implicit feedback (rating ≥ threshold)
plus uniform negative sampling. Independent of AMARS CFAgent.

Inference uses MPS/CUDA when available and batched user×item scoring.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from external_baselines.config import (
    IMPLICIT_THRESHOLD,
    NCF_BATCH_SIZE,
    NCF_EMBED_DIM,
    NCF_EPOCHS,
    NCF_LR,
    NCF_MLP_LAYERS,
    NCF_NEG_RATIO,
    NCF_SCORE_ITEM_BATCH,
    NCF_SCORE_USER_BATCH,
    NCF_WEIGHT_DECAY,
    RANDOM_SEED,
)
from external_baselines.device import pick_device


class _InteractionDataset(Dataset):
    def __init__(self, users, items, labels):
        self.users = torch.as_tensor(users, dtype=torch.long)
        self.items = torch.as_tensor(items, dtype=torch.long)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return self.users[idx], self.items[idx], self.labels[idx]


class NeuMF(nn.Module):
    def __init__(self, n_users: int, n_items: int, embed_dim: int,
                 mlp_layers: tuple):
        super().__init__()
        self.gmf_user = nn.Embedding(n_users, embed_dim)
        self.gmf_item = nn.Embedding(n_items, embed_dim)
        self.mlp_user = nn.Embedding(n_users, embed_dim)
        self.mlp_item = nn.Embedding(n_items, embed_dim)

        layers = []
        in_dim = embed_dim * 2
        for h in mlp_layers:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(embed_dim + in_dim, 1)

        for emb in (self.gmf_user, self.gmf_item, self.mlp_user, self.mlp_item):
            nn.init.normal_(emb.weight, std=0.01)

    def forward(self, users, items):
        gmf = self.gmf_user(users) * self.gmf_item(items)
        mlp = self.mlp(torch.cat([self.mlp_user(users), self.mlp_item(items)], dim=-1))
        return self.out(torch.cat([gmf, mlp], dim=-1)).squeeze(-1)


class NCFBaseline:
    """Drop-in scorer: fit(train_df) / predict(user_idx) / recommend_many(...)."""

    def __init__(
        self,
        embed_dim: int = NCF_EMBED_DIM,
        mlp_layers: tuple = NCF_MLP_LAYERS,
        epochs: int = NCF_EPOCHS,
        batch_size: int = NCF_BATCH_SIZE,
        neg_ratio: int = NCF_NEG_RATIO,
        lr: float = NCF_LR,
        weight_decay: float = NCF_WEIGHT_DECAY,
        device: str | None = None,
    ):
        self.embed_dim = embed_dim
        self.mlp_layers = mlp_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.neg_ratio = neg_ratio
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = pick_device(device)
        self.model: NeuMF | None = None
        self.n_users = 0
        self.n_items = 0
        self.is_fitted = False

    def fit(self, train_df, n_users: int, n_items: int):
        torch.manual_seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)
        self.n_users, self.n_items = n_users, n_items

        pos = train_df.loc[
            train_df["rating"] >= IMPLICIT_THRESHOLD, ["user_idx", "item_idx"]
        ]
        users = pos["user_idx"].to_numpy(dtype=np.int64)
        items = pos["item_idx"].to_numpy(dtype=np.int64)
        if len(users) == 0:
            raise ValueError("NCF: no implicit positives in train_df")

        rng = np.random.default_rng(RANDOM_SEED)
        n_pos = len(users)
        n_neg = n_pos * self.neg_ratio
        neg_u = rng.integers(0, n_users, size=n_neg, dtype=np.int64)
        neg_i = rng.integers(0, n_items, size=n_neg, dtype=np.int64)

        all_u = np.concatenate([users, neg_u])
        all_i = np.concatenate([items, neg_i])
        labels = np.concatenate([
            np.ones(n_pos, dtype=np.float32),
            np.zeros(n_neg, dtype=np.float32),
        ])

        dataset = _InteractionDataset(all_u, all_i, labels)
        loader = DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True,
            num_workers=0, drop_last=False,
        )

        print(f"Training NCF on {self.device} ...")
        self.model = NeuMF(n_users, n_items, self.embed_dim, self.mlp_layers).to(
            self.device
        )
        opt = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        loss_fn = nn.BCEWithLogitsLoss()

        self.model.train()
        for epoch in range(self.epochs):
            total, n = 0.0, 0
            for bu, bi, by in tqdm(
                loader, desc=f"NCF epoch {epoch + 1}/{self.epochs}", leave=False
            ):
                bu = bu.to(self.device, non_blocking=True)
                bi = bi.to(self.device, non_blocking=True)
                by = by.to(self.device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                logits = self.model(bu, bi)
                loss = loss_fn(logits, by)
                loss.backward()
                opt.step()
                total += float(loss.item()) * len(by)
                n += len(by)
            print(f"  NCF epoch {epoch + 1}/{self.epochs}  loss={total / max(n, 1):.4f}")

        self.model.eval()
        self.is_fitted = True
        print(f"NCF fitted on {self.device}.")

    @torch.no_grad()
    def _score_user_batch(self, user_ids: np.ndarray) -> np.ndarray:
        """Return scores shape (B, n_items) for a batch of users."""
        assert self.model is not None
        B = len(user_ids)
        out = np.empty((B, self.n_items), dtype=np.float32)
        users_t = torch.as_tensor(user_ids, dtype=torch.long, device=self.device)

        for start in range(0, self.n_items, NCF_SCORE_ITEM_BATCH):
            end = min(start + NCF_SCORE_ITEM_BATCH, self.n_items)
            I = end - start
            items_t = torch.arange(start, end, dtype=torch.long, device=self.device)
            # (B, I) → flat
            u_exp = users_t.unsqueeze(1).expand(B, I).reshape(-1)
            i_exp = items_t.unsqueeze(0).expand(B, I).reshape(-1)
            logits = self.model(u_exp, i_exp).reshape(B, I)
            out[:, start:end] = logits.detach().cpu().numpy()
        return out

    @torch.no_grad()
    def predict(self, user_idx: int, item_indices: np.ndarray | None = None) -> np.ndarray:
        assert self.is_fitted
        scores = self._score_user_batch(np.array([int(user_idx)], dtype=np.int64))[0]
        if item_indices is None:
            return scores
        return scores[np.asarray(item_indices, dtype=np.int64)]

    def recommend_many(self, user_ids, seen_items: dict, k: int) -> dict:
        """Batched top-k for many users (masks train-seen items)."""
        assert self.is_fitted
        user_ids = np.asarray(list(user_ids), dtype=np.int64)
        recs = {}
        for start in tqdm(
            range(0, len(user_ids), NCF_SCORE_USER_BATCH),
            desc="NCF recommend",
            leave=False,
        ):
            batch = user_ids[start:start + NCF_SCORE_USER_BATCH]
            scores = self._score_user_batch(batch)
            for row, u in enumerate(batch):
                s = scores[row]
                seen = seen_items.get(int(u), set())
                if seen:
                    s = s.copy()
                    s[list(seen)] = -np.inf
                recs[int(u)] = list(np.argpartition(-s, k)[:k])
                # argpartition is unordered top-k; sort those k
                top = recs[int(u)]
                recs[int(u)] = sorted(top, key=lambda i: -s[i])
        return recs

    def top_k(self, user_idx: int, k: int, exclude_seen: set | None = None) -> np.ndarray:
        scores = self.predict(user_idx)
        if exclude_seen:
            scores[list(exclude_seen)] = -np.inf
        return np.argsort(scores)[::-1][:k]
