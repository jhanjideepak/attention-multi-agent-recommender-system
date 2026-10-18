# AMARS Thesis Evaluation Report

**Generated:** 2026-10-17 15:36 UTC  
**Script:** `evaluation/thesis_baselines.py`  
**K:** 10 | **Relevance threshold:** ≥ 4.0

---

## RQ1 — Does AMARS outperform fixed hybrid baselines?

> AMARS achieved NDCG@10 of **0.0058**, an **decrease of 0.0039** (39.92% relative) compared to the best fixed-weight hybrid in this run ((d) CF+CB val-tuned (w_cf=0.05), NDCG@10 = **0.0097**).

**Validation-tuned blend (baseline d):** w_cf = **0.05**, validation NDCG@10 = **0.0121**.

### Table 5.1 — Test-set metrics (95% bootstrap CI on per-user means)

| System | Prec@10 | Rec@10 | NDCG@10 | Coverage | Users |
| --- | --- | --- | --- | --- | --- |
| (a) CF only | 0.0001 [0.0001, 0.0002] | 0.0008 [0.0005, 0.0011] | 0.0004 [0.0002, 0.0006] | 0.0045 | 26503 |
| (b) CB only (light category) | 0.0023 [0.0021, 0.0025] | 0.0176 [0.0161, 0.0190] | 0.0087 [0.0079, 0.0094] | 0.8898 | 26503 |
| (c) CF+CB 0.5/0.5 | 0.0022 [0.0020, 0.0024] | 0.0166 [0.0151, 0.0181] | 0.0078 [0.0071, 0.0086] | 0.3954 | 26503 |
| (d) CF+CB val-tuned (w_cf=0.05) | 0.0024 [0.0023, 0.0026] | 0.0192 [0.0176, 0.0208] | 0.0097 [0.0088, 0.0105] | 0.6203 | 26503 |
| Full AMARS | 0.0017 [0.0016, 0.0019] | 0.0128 [0.0115, 0.0141] | 0.0058 [0.0052, 0.0064] | 0.2390 | 26503 |

---

## RQ3 — Meta-learner feature coefficients (standardised)

**In-sample training accuracy:** 0.604

| class | log1p_n_ratings | mean_rating | std_rating | cf_confidence | cb_confidence | recency_score | cf_cb_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CF | -0.0598 | 0.0260 | 0.0071 | 0.0108 | -0.0147 | 0.0050 | 0.0108 |
| CB | 0.0332 | -0.5254 | -0.1628 | 0.0071 | 0.0345 | -0.0052 | 0.0071 |
| Temporal | 0.0266 | 0.4994 | 0.1557 | -0.0180 | -0.0198 | 0.0002 | -0.0180 |

**Intercepts:** CF=1.1506, CB=-1.7287, Temporal=0.5781

---

## RQ4 — User segmentation by train rating count

Buckets: sparse (5–20), medium (21–100), dense (>100). All users have ≥5 train ratings after preprocessing.

| Segment | N users | Mean train ratings | NDCG AMARS | NDCG CF | NDCG 0.5/0.5 | W_CF | W_CB | W_Temp | W_Trend |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sparse (5-20) | 18162 | 8.2 | 0.0056 | 0.0003 | 0.0076 | 0.4172 | 0.2419 | 0.3215 | 0.0193 |
| medium (21-100) | 1241 | 33.3 | 0.0079 | 0.0026 | 0.0090 | 0.4004 | 0.2428 | 0.3374 | 0.0194 |
| dense (>100) | 26 | 195.2 | 0.0028 | 0.0042 | 0.0028 | 0.4114 | 0.2438 | 0.3253 | 0.0195 |

### Per-segment notes

- **sparse (5-20)** (18,162 users): AMARS vs CF-only: AMARS higher; AMARS vs 0.5/0.5: 0.5/0.5 higher or equal; mean weights CF=0.42, CB=0.24.
- **medium (21-100)** (1,241 users): AMARS vs CF-only: AMARS higher; AMARS vs 0.5/0.5: 0.5/0.5 higher or equal; mean weights CF=0.40, CB=0.24.
- **dense (>100)** (26 users): AMARS vs CF-only: CF-only higher or equal; AMARS vs 0.5/0.5: 0.5/0.5 higher or equal; mean weights CF=0.41, CB=0.24.

---

## Run metadata

- Filtered catalogue: 9780 items
- Train / val / test ratings: 315178 / 52044 / 47730
- Bootstrap resamples: 1000
- Fusion blend mode: `no_trending`

## Output files

- `outputs/thesis_results_with_ci.csv`
- `outputs/thesis_segmentation.csv`
- `outputs/thesis_fusion_coefficients.csv`
- `outputs/thesis_evaluation_report.md`

---

## Console log (summary)

```
=== AMARS on Amazon Video Games (light category CB) ===
Fusion gate: ndcg (labels = best validation NDCG@K)
Fast user lookup (AMARS_FAST): on
Outputs → /Users/deepakjhanji/Downloads/AMARS/outputs/amazon_videogames/amars_george_ndcg
Loading / preprocessing Amazon (MovieLens outputs untouched) ...
Train/val/test: 315,178 / 52,044 / 47,730
Catalogue: 9,780 items | Users: 46,810
Light category CB features: 273 (273 names)
Fitting agents (unchanged AMARS code; category matrix → CB) ...
Tuning CF/CB blend on validation NDCG@10 ...
  Best w_cf = 0.05  (val NDCG@10 = 0.0121)

=== Amazon AMARS baselines (test set) ===
(a) CF only | NDCG@10=0.0004 [0.0002,0.0006] | Prec=0.0001 Rec=0.0008 Cov=0.0045
(b) CB only (light category) | NDCG@10=0.0087 [0.0079,0.0094] | Prec=0.0023 Rec=0.0176 Cov=0.8898
(c) CF+CB 0.5/0.5 | NDCG@10=0.0078 [0.0071,0.0086] | Prec=0.0022 Rec=0.0166 Cov=0.3954
(d) CF+CB val-tuned (w_cf=0.05) | NDCG@10=0.0097 [0.0088,0.0105] | Prec=0.0024 Rec=0.0192 Cov=0.6203
Full AMARS | NDCG@10=0.0058 [0.0052,0.0064] | Prec=0.0017 Rec=0.0128 Cov=0.2390
Saved → /Users/deepakjhanji/Downloads/AMARS/outputs/amazon_videogames/amars_george_ndcg/thesis_results_with_ci.csv

=== User segmentation (RQ4) ===
Saved → /Users/deepakjhanji/Downloads/AMARS/outputs/amazon_videogames/amars_george_ndcg/thesis_segmentation.csv
Saved → /Users/deepakjhanji/Downloads/AMARS/outputs/amazon_videogames/amars_george_ndcg/thesis_fusion_coefficients.csv
```
