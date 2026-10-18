# External Baselines vs AMARS — Comparison Report

**Generated:** 2026-08-01 18:18 UTC  
**Script:** `python -m external_baselines.evaluate`  
**K:** 10 | **Relevance threshold:** ≥ 4.0

> This run is **independent** of `evaluation/ablation.py` and `evaluation/thesis_baselines.py`. Existing AMARS ablation / thesis outputs are not modified.

---

## External baselines (this run)

| System | Prec@10 | Rec@10 | NDCG@10 | Coverage | Users |
| --- | --- | --- | --- | --- | --- |
| (e) NCF (NeuMF) | 0.0021 [0.0019, 0.0022] | 0.0155 [0.0140, 0.0170] | 0.0081 [0.0073, 0.0088] | 0.0331 | 26503 |
| (f) LightFM (category features) | 0.0050 [0.0048, 0.0053] | 0.0385 [0.0362, 0.0406] | 0.0200 [0.0188, 0.0212] | 0.5708 | 26503 |
| (g) MultVAE | 0.0069 [0.0065, 0.0072] | 0.0545 [0.0519, 0.0571] | 0.0285 [0.0271, 0.0300] | 0.5938 | 26503 |

---

## AMARS thesis table (loaded if available)

Source: `/Users/deepakjhanji/Downloads/AMARS/outputs/amazon_videogames/amars/thesis_results_with_ci.csv`

| System | Prec@10 | Rec@10 | NDCG@10 | Coverage | Users |
| --- | --- | --- | --- | --- | --- |
| (a) CF only | 0.0001 [0.0001, 0.0002] | 0.0008 [0.0005, 0.0011] | 0.0004 [0.0002, 0.0006] | 0.0045 | 26503 |
| (b) CB only (light category) | 0.0023 [0.0021, 0.0025] | 0.0176 [0.0161, 0.0190] | 0.0087 [0.0079, 0.0094] | 0.8898 | 26503 |
| (c) CF+CB 0.5/0.5 | 0.0022 [0.0020, 0.0024] | 0.0166 [0.0151, 0.0181] | 0.0078 [0.0071, 0.0086] | 0.3954 | 26503 |
| (d) CF+CB val-tuned (w_cf=0.05) | 0.0024 [0.0023, 0.0026] | 0.0192 [0.0176, 0.0208] | 0.0097 [0.0088, 0.0105] | 0.6203 | 26503 |
| Full AMARS | 0.0018 [0.0017, 0.0020] | 0.0138 [0.0124, 0.0152] | 0.0064 [0.0057, 0.0070] | 0.2999 | 26503 |

---

## Side-by-side NDCG@K (for thesis writing)

| System | Source | NDCG@K |
| --- | --- | --- |
| (a) CF only | AMARS thesis | 0.0004 [0.0002, 0.0006] |
| (b) CB only (light category) | AMARS thesis | 0.0087 [0.0079, 0.0094] |
| (c) CF+CB 0.5/0.5 | AMARS thesis | 0.0078 [0.0071, 0.0086] |
| (d) CF+CB val-tuned (w_cf=0.05) | AMARS thesis | 0.0097 [0.0088, 0.0105] |
| Full AMARS | AMARS thesis | 0.0064 [0.0057, 0.0070] |
| (e) NCF (NeuMF) | External baselines | 0.0081 [0.0073, 0.0088] |
| (f) LightFM (category features) | External baselines | 0.0200 [0.0188, 0.0212] |
| (g) MultVAE | External baselines | 0.0285 [0.0271, 0.0300] |

**Best AMARS-table system:** (d) CF+CB val-tuned (w_cf=0.05) (NDCG=0.0097)

**Best external baseline:** (g) MultVAE (NDCG=0.0285)

**ΔNDCG (best AMARS-table − best external):** -0.0189

---

## Run metadata

- Models: ncf, lightfm, multvae
- Train / val / test ratings: 315178 / 52044 / 47730
- Catalogue items: 9780
- Implicit train threshold: ≥ 4.0
- Device: mps
- Max eval users: all
- Bootstrap resamples: 1000

## Output files

- `/Users/deepakjhanji/Downloads/AMARS/outputs/amazon_videogames/external_baselines/external_baseline_results.csv`
- `/Users/deepakjhanji/Downloads/AMARS/outputs/amazon_videogames/external_baselines/external_baselines_vs_amars.md`

---

## Console log (summary)

```
=== External baselines on Amazon Video Games ===
Models: ncf, lightfm, multvae
Train/val/test: 315,178 / 52,044 / 47,730
Catalogue: 9,780 | category features: 273
Evaluating 31,940 test users | device=mps

Fitting ncf ...
Recommending top-10 for (e) NCF (NeuMF) ...
(e) NCF (NeuMF) | NDCG@10=0.0081 [0.0073,0.0088] | Prec=0.0021 Rec=0.0155 Cov=0.0331

Fitting lightfm ...
Recommending top-10 for (f) LightFM (category features) ...
(f) LightFM (category features) | NDCG@10=0.0200 [0.0188,0.0212] | Prec=0.0050 Rec=0.0385 Cov=0.5708

Fitting multvae ...
Recommending top-10 for (g) MultVAE ...
(g) MultVAE | NDCG@10=0.0285 [0.0271,0.0300] | Prec=0.0069 Rec=0.0545 Cov=0.5938
Saved → /Users/deepakjhanji/Downloads/AMARS/outputs/amazon_videogames/external_baselines/external_baseline_results.csv
```
