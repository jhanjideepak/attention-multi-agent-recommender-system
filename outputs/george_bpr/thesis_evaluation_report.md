# AMARS Thesis Evaluation Report

**Generated:** 2026-10-16 09:26 UTC  
**Script:** `evaluation/thesis_baselines.py`  
**K:** 10 | **Relevance threshold:** ≥ 4.0

---

## RQ1 — Does AMARS outperform fixed hybrid baselines?

> AMARS achieved NDCG@10 of **0.0291**, an **decrease of 0.0165** (36.24% relative) compared to the best fixed-weight hybrid in this run ((d) CF+CB val-tuned (w_cf=0.60), NDCG@10 = **0.0456**).

**Validation-tuned blend (baseline d):** w_cf = **0.60**, validation NDCG@10 = **0.0501**.

### Table 5.1 — Test-set metrics (95% bootstrap CI on per-user means)

| System | Prec@10 | Rec@10 | NDCG@10 | Coverage | Users |
| --- | --- | --- | --- | --- | --- |
| (a) CF only | 0.0109 [0.0107, 0.0111] | 0.0162 [0.0158, 0.0166] | 0.0156 [0.0153, 0.0159] | 0.0299 | 131278 |
| (b) CB only | 0.0082 [0.0080, 0.0084] | 0.0167 [0.0163, 0.0172] | 0.0140 [0.0136, 0.0143] | 0.2060 | 131278 |
| (c) CF+CB 0.5/0.5 | 0.0259 [0.0256, 0.0262] | 0.0445 [0.0438, 0.0452] | 0.0448 [0.0442, 0.0454] | 0.0684 | 131278 |
| (d) CF+CB val-tuned (w_cf=0.60) | 0.0271 [0.0267, 0.0274] | 0.0458 [0.0451, 0.0465] | 0.0456 [0.0450, 0.0462] | 0.0514 | 131278 |
| Full AMARS | 0.0160 [0.0157, 0.0162] | 0.0300 [0.0295, 0.0306] | 0.0291 [0.0285, 0.0295] | 0.1525 | 131278 |

---

## RQ3 — Meta-learner feature coefficients (standardised)

**In-sample training accuracy:** 0.856

| class | log1p_n_ratings | mean_rating | std_rating | cf_confidence | cb_confidence | recency_score | cf_cb_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CF | -0.0038 | -0.0355 | -0.0027 | -0.0067 | 0.0081 | 0.0079 | -0.0067 |
| CB | 0.0020 | 0.0729 | 0.0133 | 0.0176 | -0.0070 | -0.0111 | 0.0176 |
| Temporal | 0.0006 | -0.0382 | -0.0037 | -0.0079 | 0.0073 | 0.0078 | -0.0079 |

**Intercepts:** CF=-1.6741, CB=3.3500, Temporal=-1.6735

---

## RQ4 — User segmentation by train rating count

Buckets: sparse (5–20), medium (21–100), dense (>100). All users have ≥5 train ratings after preprocessing.

| Segment | N users | Mean train ratings | NDCG AMARS | NDCG CF | NDCG 0.5/0.5 | W_CF | W_CB | W_Temp | W_Trend |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sparse (5-20) | 17173 | 17.7 | 0.0362 | 0.0133 | 0.0542 | 0.2003 | 0.7821 | 0.0016 | 0.0160 |
| medium (21-100) | 72839 | 49.1 | 0.0279 | 0.0098 | 0.0378 | 0.2003 | 0.7822 | 0.0015 | 0.0160 |
| dense (>100) | 41266 | 283.8 | 0.0281 | 0.0267 | 0.0533 | 0.2003 | 0.7823 | 0.0014 | 0.0160 |

### Per-segment notes

- **sparse (5-20)** (17,173 users): AMARS vs CF-only: AMARS higher; AMARS vs 0.5/0.5: 0.5/0.5 higher or equal; mean weights CF=0.20, CB=0.78.
- **medium (21-100)** (72,839 users): AMARS vs CF-only: AMARS higher; AMARS vs 0.5/0.5: 0.5/0.5 higher or equal; mean weights CF=0.20, CB=0.78.
- **dense (>100)** (41,266 users): AMARS vs CF-only: AMARS higher; AMARS vs 0.5/0.5: 0.5/0.5 higher or equal; mean weights CF=0.20, CB=0.78.

---

## Run metadata

- Filtered catalogue: 15451 items
- Train / val / test ratings: 15917425 / 1938343 / 2109065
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
Fusion gate: bpr (CF/CB floors on)
Fast user lookup (AMARS_FAST): on
Outputs → /Users/deepakjhanji/Downloads/AMARS/outputs/george_bpr
Loading and preprocessing ...
Train/val/test: 15,917,425 / 1,938,343 / 2,109,065
Catalogue: 15,451 items
Fitting agents ...
Tuning CF/CB blend on validation NDCG@10 ...
  Best w_cf = 0.60  (val NDCG@10 = 0.0501)

=== Thesis baselines (test set) ===
(a) CF only | NDCG@10=0.0156 [0.0153,0.0159] | Prec=0.0109 Rec=0.0162 Cov=0.0299
(b) CB only | NDCG@10=0.0140 [0.0136,0.0143] | Prec=0.0082 Rec=0.0167 Cov=0.2060
(c) CF+CB 0.5/0.5 | NDCG@10=0.0448 [0.0442,0.0454] | Prec=0.0259 Rec=0.0445 Cov=0.0684
(d) CF+CB val-tuned (w_cf=0.60) | NDCG@10=0.0456 [0.0450,0.0462] | Prec=0.0271 Rec=0.0458 Cov=0.0514
Full AMARS | NDCG@10=0.0291 [0.0285,0.0295] | Prec=0.0160 Rec=0.0300 Cov=0.1525
Saved → /Users/deepakjhanji/Downloads/AMARS/outputs/george_bpr/thesis_results_with_ci.csv

=== User segmentation (RQ4) ===
sparse (5-20) (n=17,173) | NDCG AMARS=0.0362 CF=0.0133 0.5/0.5=0.0542 | weights CF=0.20 CB=0.78
medium (21-100) (n=72,839) | NDCG AMARS=0.0279 CF=0.0098 0.5/0.5=0.0378 | weights CF=0.20 CB=0.78
dense (>100) (n=41,266) | NDCG AMARS=0.0281 CF=0.0267 0.5/0.5=0.0533 | weights CF=0.20 CB=0.78
Saved → /Users/deepakjhanji/Downloads/AMARS/outputs/george_bpr/thesis_segmentation.csv
Saved → /Users/deepakjhanji/Downloads/AMARS/outputs/george_bpr/thesis_fusion_coefficients.csv
```
