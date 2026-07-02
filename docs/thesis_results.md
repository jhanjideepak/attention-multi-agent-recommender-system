# Chapter 5 — Baselines, Main Results Table, and RQ1 Headline

Data from the **final `main.py` run** (`outputs/ablation_results.csv`, `FUSION_BLEND_MODE = "no_trending"`).  
Test set: 2,109,065 ratings, 131,278 users with ≥1 relevant item (rating ≥ 4.0). K = 10.

---

## 5.1 Baseline specifications

AMARS is compared against **four baselines** plus the full system. All methods share the same preprocessing, train/val/test split, and catalogue (15,451 items after filtering).

### (a) CF-only — SVD with bias

| Item | Specification |
|------|----------------|
| Model | \(\hat{r}_{u,i} = \mu + b_u + b_i + \mathbf{U}_u \cdot \mathbf{V}_i\) |
| Training | Bias-centred sparse matrix; truncated SVD (`scipy.sparse.linalg.svds`) |
| **k** | 50 latent factors |
| Data | Train split only (15,917,425 ratings) |
| Inference | Rank all unseen items by predicted rating; mask train-rated items |

**Implementation:** `agents/cf_agent.py`, `CFAgent.predict()`.

---

### (b) CB-only — Tag Genome cosine similarity

| Item | Specification |
|------|----------------|
| Item vectors | Tag Genome matrix (15,451 × 1,128), L2-normalised per movie |
| User profile | Rating-weighted average of genome vectors; weights = max(r − μ, 0.1) |
| Score | Cosine similarity (= dot product of normalised vectors) |
| Inference | Rank unseen items by similarity; mask train-rated items |

**Implementation:** `agents/cb_agent.py`, `CBAgent.predict()`.

---

### (c) Fixed-weight hybrid — 0.5 / 0.5 (CF + CB)

| Item | Specification |
|------|----------------|
| Blend | \(\text{score}(i) = 0.5 \cdot \text{norm}(\text{CF}_i) + 0.5 \cdot \text{norm}(\text{CB}_i)\) |
| Normalisation | Per-user min–max to [0, 1] before blending |
| Weights | **Fixed** for all users (no learning, no temporal/trending) |
| Inference | Mask seen items; rank by blended score |

**Implementation:** `evaluation/ablation.py`, `_recommend_equal_blend()`.

---

### (d) Fixed-weight hybrid — best blend (validation-tuned)

| Item | Specification |
|------|----------------|
| Search | CF weight \(w \in \{0.00, 0.05, \ldots, 1.00\}\); CB weight = \(1 - w\) |
| Blend | \(\text{score}(i) = w \cdot \text{norm}(\text{CF}_i) + (1-w) \cdot \text{norm}(\text{CB}_i)\) |
| Tuning metric | **NDCG@10** on the **validation** split (relevance ≥ 4.0) |
| Selection | \(w^\* = \arg\max_w \text{NDCG@10}_\text{val}(w)\) |
| Test evaluation | Apply \(w^\*\) unchanged on the held-out **test** split |

**Status:** Not included in the default `main.py` ablation. Run:

```bash
python -m evaluation.thesis_baselines
```

to append this row to `outputs/thesis_results_with_ci.csv`. Until then, use **(c) 0.5/0.5** as the best *reported* fixed hybrid (NDCG@10 = 0.0448).

---

### Full AMARS (proposed system)

| Item | Specification |
|------|----------------|
| Experts | CF + CB + Temporal (+ Trending prior in weights) |
| Fusion | Logistic meta-learner → softmax weights (7 user features; val MSE labels) |
| Blend mode | `no_trending` — temporal capped at 10% in score mix; trending scores excluded |
| Inference | Per-user weighted blend of min–max normalised expert vectors |

**Implementation:** `agents/fusion_agent.py` + `main.py` Step 5.

---

## 5.2 Main results table

### Table 5.1 — Test-set performance (point estimates)

From `outputs/ablation_results.csv` (final run). **95% bootstrap CIs** — see §5.3.

| System | Precision@10 | Recall@10 | NDCG@10 | Coverage |
|--------|-------------:|----------:|--------:|---------:|
| **Full AMARS** | 0.0261 | 0.0443 | **0.0438** | 0.0454 |
| (d) Best CF/CB blend (val-tuned)* | *pending* | *pending* | *pending* | *pending* |
| (c) CF+CB fixed 0.5/0.5 | 0.0259 | 0.0445 | **0.0448** | 0.0684 |
| (a) CF only | 0.0109 | 0.0162 | 0.0156 | 0.0299 |
| (b) CB only | 0.0082 | 0.0167 | 0.0140 | 0.2060 |

\*Run `python -m evaluation.thesis_baselines` to fill.

**Supplementary ablations** (not primary baselines):

| System | NDCG@10 |
|--------|--------:|
| AMARS without Temporal | 0.0415 |
| AMARS without Trending | 0.0395 |

---

### Table 5.1b — With 95% bootstrap CI (template)

After running `thesis_baselines`, format as:

| System | NDCG@10 (95% CI) | Precision@10 (95% CI) | Recall@10 (95% CI) | Coverage (95% CI) |
|--------|------------------|------------------------|--------------------|--------------------|
| Full AMARS | 0.0438 [0.XXXX, 0.XXXX] | … | … | … |
| Best val-tuned hybrid | … | … | … | … |
| CF+CB 0.5/0.5 | 0.0448 […, …] | … | … | … |
| CF only | 0.0156 […, …] | … | … | … |
| CB only | 0.0140 […, …] | … | … | … |

**Bootstrap method:** Per-user bootstrap, 1,000 resamples, 95% percentile interval on the mean per-user metric (users with ≥1 relevant test item).

---

## 5.3 RQ1 headline sentence

### If your RQ1 asks whether AMARS **beats** the best fixed hybrid

**Honest result from the final run** (best *reported* fixed hybrid = 0.5/0.5):

> AMARS achieved NDCG@10 of **0.0438**, a **decrease of 0.0010** (2.3% relative) compared to the best fixed-weight hybrid baseline evaluated on the test set (CF+CB 0.5/0.5, NDCG@10 = **0.0448**).

Alternative wording:

> AMARS achieved NDCG@10 of 0.0438 on MovieLens 20M, marginally below the 0.5/0.5 CF+CB fixed blend (0.0448, Δ = −0.0010), while substantially outperforming CF-only (0.0156) and CB-only (0.0140) baselines.

### If validation-tuned blend (d) is run and beats 0.5/0.5

Replace the comparison baseline with the tuned \(w^\*\) and update Δ accordingly.

### Relative improvements vs single agents (for discussion)

| Comparison | ΔNDCG@10 | Relative |
|------------|----------|----------|
| AMARS vs CF only | +0.0282 | +181% |
| AMARS vs CB only | +0.0298 | +213% |
| AMARS vs 0.5/0.5 blend | **−0.0010** | −2.3% |

---

## 5.4 Evaluation protocol (for methods section)

| Setting | Value |
|---------|-------|
| Relevance threshold | Rating ≥ 4.0 (`RELEVANCE_THRESHOLD`) |
| K | 10 |
| Users in mean | 131,278 (skip users with no relevant test items) |
| Seen items | Training-rated items masked (−∞) |
| Coverage | \|unique recommended items\| / 15,451 |

---

## 5.5 What to cite in the thesis

1. **Baselines (a)–(c):** Fully implemented; numbers in Table 5.1 are from a completed run.
2. **Baseline (d):** Specified above; run `evaluation/thesis_baselines.py` for the number.
3. **Bootstrap CIs:** Same script; not in the original `ablation_results.csv`.
4. **Do not claim** AMARS beats the 0.5/0.5 hybrid on NDCG@10 unless a new run shows otherwise.
5. **Ablation names:** “AMARS – Temporal” = without Temporal; “AMARS – Trending” = without Trending.

---

## 5.6 LaTeX table (copy-paste)

```latex
\begin{table}[t]
\centering
\caption{Test-set recommendation performance (MovieLens 20M, $K{=}10$, relevance ${\geq}4$).}
\label{tab:main-results}
\begin{tabular}{lrrrr}
\toprule
System & Prec@10 & Rec@10 & NDCG@10 & Coverage \\
\midrule
Full AMARS          & 0.0261 & 0.0443 & 0.0438 & 0.0454 \\
CF+CB 0.5/0.5       & 0.0259 & 0.0445 & 0.0448 & 0.0684 \\
CF only             & 0.0109 & 0.0162 & 0.0156 & 0.0299 \\
CB only             & 0.0082 & 0.0167 & 0.0140 & 0.2060 \\
\bottomrule
\end{tabular}
\end{table}
```

Add a row for val-tuned hybrid and CI columns once `thesis_baselines` has been run.
