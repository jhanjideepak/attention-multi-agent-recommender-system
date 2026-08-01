# External Baselines vs AMARS — Comparison Report

**Generated:** 2026-08-01 02:05 UTC  
**Script:** `python -m external_baselines.evaluate`  
**K:** 10 | **Relevance threshold:** ≥ 4.0

> This run is **independent** of `evaluation/ablation.py` and `evaluation/thesis_baselines.py`. Existing AMARS ablation / thesis outputs are not modified.

---

## External baselines (this run)

| System | Prec@10 | Rec@10 | NDCG@10 | Coverage | Users |
| --- | --- | --- | --- | --- | --- |
| (e) NCF (NeuMF) | 0.0442 [0.0437, 0.0446] | 0.0812 [0.0802, 0.0820] | 0.0706 [0.0699, 0.0714] | 0.1532 | 131278 |
| (f) LightFM | 0.0529 [0.0524, 0.0534] | 0.0948 [0.0938, 0.0959] | 0.0841 [0.0833, 0.0849] | 0.2718 | 131278 |
| (g) MultVAE | 0.0542 [0.0537, 0.0547] | 0.1054 [0.1043, 0.1064] | 0.0876 [0.0868, 0.0884] | 0.3813 | 131278 |

---

## AMARS thesis table (loaded if available)

Source: `/Users/deepakjhanji/Downloads/AMARS/outputs/thesis_results_with_ci.csv`

| System | Prec@10 | Rec@10 | NDCG@10 | Coverage | Users |
| --- | --- | --- | --- | --- | --- |
| (a) CF only | 0.0109 [0.0107, 0.0111] | 0.0162 [0.0158, 0.0166] | 0.0156 [0.0153, 0.0159] | 0.0299 | 131278 |
| (b) CB only | 0.0082 [0.0080, 0.0084] | 0.0167 [0.0163, 0.0172] | 0.0140 [0.0136, 0.0143] | 0.2060 | 131278 |
| (c) CF+CB 0.5/0.5 | 0.0259 [0.0256, 0.0262] | 0.0445 [0.0438, 0.0452] | 0.0448 [0.0442, 0.0454] | 0.0684 | 131278 |
| (d) CF+CB val-tuned (w_cf=0.60) | 0.0271 [0.0267, 0.0274] | 0.0458 [0.0451, 0.0465] | 0.0456 [0.0450, 0.0462] | 0.0514 | 131278 |
| Full AMARS | 0.0261 [0.0257, 0.0264] | 0.0443 [0.0436, 0.0450] | 0.0438 [0.0432, 0.0444] | 0.0454 | 131278 |

---

## Side-by-side NDCG@K (for thesis writing)

| System | Source | NDCG@K |
| --- | --- | --- |
| (a) CF only | AMARS thesis | 0.0156 [0.0153, 0.0159] |
| (b) CB only | AMARS thesis | 0.0140 [0.0136, 0.0143] |
| (c) CF+CB 0.5/0.5 | AMARS thesis | 0.0448 [0.0442, 0.0454] |
| (d) CF+CB val-tuned (w_cf=0.60) | AMARS thesis | 0.0456 [0.0450, 0.0462] |
| Full AMARS | AMARS thesis | 0.0438 [0.0432, 0.0444] |
| (e) NCF (NeuMF) | External baselines | 0.0706 [0.0699, 0.0714] |
| (f) LightFM | External baselines | 0.0841 [0.0833, 0.0849] |
| (g) MultVAE | External baselines | 0.0876 [0.0868, 0.0884] |

**Best AMARS-table system:** (d) CF+CB val-tuned (w_cf=0.60) (NDCG=0.0456)

**Best external baseline:** (g) MultVAE (NDCG=0.0876)

**ΔNDCG (best AMARS-table − best external):** -0.0421

---

## Run metadata

- Models: ncf, lightfm, multvae
- Train / val / test ratings: 15917425 / 1938343 / 2109065
- Catalogue items: 15451
- Implicit train threshold: ≥ 4.0
- Device: mps
- Max eval users: all
- Bootstrap resamples: 1000

## Output files

- `/Users/deepakjhanji/Downloads/AMARS/outputs/external_baselines/external_baseline_results.csv`
- `/Users/deepakjhanji/Downloads/AMARS/outputs/external_baselines/external_baselines_vs_amars.md`

---

## Console log (summary)

```
=== External baselines (independent of AMARS ablation) ===
Models: ncf, lightfm, multvae
Loading and preprocessing (shared utils; no AMARS agent fit) ...
Train/val/test: 15,917,425 / 1,938,343 / 2,109,065
Catalogue: 15,451 items | Users: 138,493
Evaluating 138,493 test users (max_eval_users=None)
Torch device: mps

Fitting ncf ...
  (e) NCF (NeuMF) device: mps
Recommending top-10 for (e) NCF (NeuMF) (batched) ...
(e) NCF (NeuMF) | NDCG@10=0.0706 [0.0699,0.0714] | Prec=0.0442 Rec=0.0812 Cov=0.1532

Fitting lightfm ...
Recommending top-10 for (f) LightFM (batched) ...
(f) LightFM | NDCG@10=0.0841 [0.0833,0.0849] | Prec=0.0529 Rec=0.0948 Cov=0.2718

Fitting multvae ...
  (g) MultVAE device: mps
Recommending top-10 for (g) MultVAE (batched) ...
(g) MultVAE | NDCG@10=0.0876 [0.0868,0.0884] | Prec=0.0542 Rec=0.1054 Cov=0.3813
Saved → /Users/deepakjhanji/Downloads/AMARS/outputs/external_baselines/external_baseline_results.csv
Loaded AMARS thesis results for comparison ← /Users/deepakjhanji/Downloads/AMARS/outputs/thesis_results_with_ci.csv
```
