# Chapter 5 — Results and Analysis (Thesis Guide)

Maps each subsection to a **research question (RQ)**, states where the **headline finding** appears, and uses **actual numbers** from the final pipeline run where available. Items marked **[RUN]** need `python -m evaluation.thesis_baselines` or a new segmentation script.

---

## Chapter framing — RQ map

| Section | Research question (example wording) | Headline finding here? |
|---------|-------------------------------------|------------------------|
| **5.1** Baselines | What are we comparing against? | No — setup |
| **5.2** Main results table | **RQ1:** Does AMARS outperform fixed hybrid baselines on NDCG@10? | **Yes — first paragraph** |
| **5.3** Ablation | **RQ2:** Which agents contribute measurable gains? | Partial — ΔNDCG table |
| **5.4** Meta-learner | **RQ3:** Which user features drive expert preference? | Coefficient table |
| **5.5** User segments | **RQ4:** Does AMARS help sparse vs dense users? | Segment bar charts |
| **5.6** Worked examples | **RQ5:** Are explanations plausible and aligned with weights? | Qualitative — 3–5 users |
| **5.7** Limitations | Threats to validity | Honest interpretation |

**Reader signpost (opening paragraph of Chapter 5):**

> *This chapter answers RQ1 in §5.2 (main table, first sentence), RQ2 in §5.3 (ablation), RQ3 in §5.4 (fusion coefficients), RQ4 in §5.5 (user segments), and RQ5 in §5.6 (worked examples). The principal quantitative finding is stated in the opening line of §5.2.*

---

## 5.1 Baseline specifications

See **`docs/thesis_results.md` §5.1** for full text. Summary:

| ID | System | Description |
|----|--------|-------------|
| (a) | CF-only | SVD k=50 + global/user/item bias |
| (b) | CB-only | Tag Genome cosine similarity |
| (c) | Fixed 0.5/0.5 | Equal min–max CF+CB, no learning |
| (d) | Val-tuned hybrid | Grid search \(w_{cf} \in [0,1]\) on val NDCG@10 **[RUN]** |
| — | **Full AMARS** | Learned fusion + Temporal (trending prior only in weights) |

All share: MovieLens 20M filtered, chronological 80/10/10 split, K=10, relevance ≥ 4.0.

---

## 5.2 Main results table (RQ1 — headline)

### Headline sentence (use actual final run)

> **AMARS achieved NDCG@10 of 0.0438 on the held-out test set, a decrease of 0.0010 (2.3% relative) compared to the best fixed-weight hybrid baseline evaluated in this run (CF+CB 0.5/0.5, NDCG@10 = 0.0448).** AMARS substantially outperformed CF-only (0.0156) and CB-only (0.0140) single-expert baselines.

*If baseline (d) is run and beats 0.5/0.5, replace the comparison baseline with the tuned \(w^\*\).*

### Table 5.1 — Point estimates (test set, final run)

| System | Precision@10 | Recall@10 | NDCG@10 | Coverage |
|--------|-------------:|----------:|--------:|---------:|
| **Full AMARS** | 0.0261 | 0.0443 | **0.0438** | 0.0454 |
| (d) Val-tuned CF/CB | *[RUN]* | *[RUN]* | *[RUN]* | *[RUN]* |
| (c) CF+CB 0.5/0.5 | 0.0259 | 0.0445 | **0.0448** | 0.0684 |
| (a) CF only | 0.0109 | 0.0162 | 0.0156 | 0.0299 |
| (b) CB only | 0.0082 | 0.0167 | 0.0140 | 0.2060 |

**Users evaluated:** 131,278 (with ≥1 relevant test item). **Source:** `outputs/ablation_results.csv`.

### Table 5.1b — With 95% CI (per-user bootstrap, B=1000) **[RUN]**

```bash
python -m evaluation.thesis_baselines
```

→ `outputs/thesis_results_with_ci.csv`

Format each cell as: `0.0438 [0.0421, 0.0455]`.

**Bootstrap protocol (methods footnote):** For each user with relevant test items, compute Precision@10, Recall@10, NDCG@10; resample users with replacement 1,000 times; report 2.5th and 97.5th percentiles of the mean. Coverage is catalogue-level (unique recommended items / 15,451) — report point estimate unless you bootstrap at item level separately.

---

## 5.3 Ablation study (RQ2)

### What the code actually runs

`evaluation/ablation.py` does **not** drop CF or CB from Full AMARS individually. It reports:

| Configuration | Meaning | NDCG@10 | ΔNDCG vs Full AMARS |
|---------------|---------|--------:|--------------------:|
| **Full AMARS** | Learned fusion (`no_trending` blend) | 0.0438 | 0.0000 |
| **CF+CB fixed 0.5/0.5** | **No learned attention** — equal CF/CB | 0.0448 | **+0.0010** |
| **AMARS – Temporal** | Without Temporal in blend* | 0.0415 | −0.0023 |
| **AMARS – Trending** | Without Trending in blend* | 0.0395 | −0.0043 |
| CF only | Only CF expert | 0.0156 | −0.0282 |
| CB only | Only CB expert | 0.0140 | −0.0298 |

\*Ablation variants use manual weight redistribution; see `ablation.py` — not identical to `fuse()` but isolates component contribution.

### Thesis wording for “dropping components”

| Component removed / replaced | Interpretation | Finding |
|------------------------------|----------------|---------|
| **Attention** (→ equal 0.5/0.5) | Static blend beats learned fusion | **Attention adds no gain** on NDCG@10 in this run; fixed hybrid is slightly better |
| **Temporal** | Ablation variant without temporal scores | Full system **+0.0023** NDCG vs variant — modest temporal contribution |
| **Trending** | Ablation variant without trending scores | Full system **+0.0043** NDCG vs variant — trending blend helps vs that variant |
| **CF** (compare to CF-only) | Single expert vs full system | Full AMARS **+0.0282** — multi-expert fusion far above CF alone |
| **CB** (compare to CB-only) | Single expert vs full system | Full AMARS **+0.0298** — fusion far above CB alone |

**Valid thesis sentence:**

> *Removing learned attention in favour of a fixed 0.5/0.5 CF+CB hybrid did not hurt performance; it improved NDCG@10 by 0.0010. Temporal and trending components contribute modestly when comparing ablation variants, but no single added agent closes the gap to the simple hybrid baseline.*

---

## 5.4 Meta-learner analysis (RQ3)

### Model recap

- **7 features** (standardised): log(1+n_ratings), mean_rating, std_rating, cf_confidence, cb_confidence, recency_score, cf_cb_ratio  
- **3 classes:** CF (0), CB (1), Temporal (2) — winner = lowest val MSE  
- **Classifier:** Multinomial logistic regression, C=0.3  
- **In-sample accuracy:** 0.639 (138,493 users)

### Extracting coefficients **[RUN once after fit]**

```python
feature_names = [
    "log1p_n_ratings", "mean_rating", "std_rating",
    "cf_confidence", "cb_confidence", "recency_score", "cf_cb_ratio",
]
for i, cls in enumerate(["CF", "CB", "Temporal"]):
    print(cls, fusion_agent.clf.coef_[i])
print("Intercepts:", fusion_agent.clf.intercept_)
```

Report **standardised coefficients** (already on scaled features in `clf.coef_`).

### Expected directions (hypotheses — verify against your extracted table)

| Feature | Hypothesis for CF class | Hypothesis for CB class |
|---------|-------------------------|-------------------------|
| log1p(n_ratings) | **+** more ratings → CF wins | **−** sparse users → CB wins |
| cf_confidence | **+** strong latent norm → CF | **−** |
| cb_confidence | **−** | **+** strong profile → CB |
| cf_cb_ratio | **+** high ratio → CF | **−** |
| recency_score | Ambiguous | **+** if recent activity favours temporal/CB |

### What we know without coefficient dump (200-user sample, notebook 05)

| Weight | Mean | Min | Max |
|--------|------|-----|-----|
| CF | 0.489 | 0.249 | 0.641 |
| CB | 0.231 | 0.222 | 0.285 |
| Temporal | 0.261 | 0.119 | 0.501 |
| Trending | 0.018 | 0.018 | 0.020 |

**Scatter (notebook 05):** CF weight **increases** with train rating count; CB weight stays **flat ~0.23** (not rising to 0.7+ for sparse users).

**Discussion point:** `FUSION_MIN_CF_WEIGHT = 0.25` and `FUSION_MIN_CB_WEIGHT = 0.25` **floor** weights, so CB rarely dominates — this may contradict a prior hypothesis that cold users get ~70% CB weight.

---

## 5.5 User segmentation (RQ4) **[PARTIAL — needs full eval script]**

### Important: post-filtering, all users have ≥5 train ratings

`MIN_USER_RATINGS = 5` removes users below 5 ratings. The **&lt;5 bucket is empty** after preprocessing. Use train rating count buckets:

| Segment | Train ratings | Notes |
|---------|---------------|--------|
| **Sparse** | 5–20 | Near minimum history |
| **Medium** | 21–100 | Typical active user |
| **Dense** | &gt;100 | Heavy raters |

### Expected thesis analysis (per segment) **[RUN]**

For each segment, report:

1. Mean NDCG@10: Full AMARS vs (a) CF vs (c) 0.5/0.5  
2. Mean CF and CB attention weights  

**Suggested figure:** grouped bar chart (NDCG by segment × system) + line plot (mean CB weight vs segment).

### Hypothesis vs actual (honest preview)

| Hypothesis | Actual evidence so far |
|------------|------------------------|
| Sparse users → high CB weight (~0.7+) | **Not observed** — CB mean ~0.23 across 200-user sample (floors + CF dominance) |
| AMARS ≫ CF-only on sparse users | **Likely true** — CF-only NDCG 0.0156 globally; fusion ~0.044 |
| Dense users → higher CF weight | **Supported** in notebook 05 scatter (CF weight vs n_ratings) |

**Thesis sentence if segmentation confirms:**

> *AMARS improved substantially over CF-only across all density segments, but learned CB weights remained near the 25% floor rather than rising to 70%+ for sparse users, suggesting fusion constraints limit the intended cold-start behaviour.*

---

## 5.6 Worked examples (RQ5 — qualitative)

### Three representative users (from final `main.py` Step 7)

All three are **CF-dominant** under final config (expected given weight floors).

---

#### Example A — “Standard” user (User 1)

**Profile:** Mid-to-high train activity (typical MovieLens user).  
**Fusion weights:** CF **0.43** | CB 0.24 | Temporal **0.31** | Trending 0.02  

| Rank | Recommendation | Explanation (verbatim) |
|------|----------------|------------------------|
| 1 | Shawshank Redemption, The (1994) | Recommended because users who share your rating history also rated 'Shawshank Redemption, The (1994)' highly (Collaborative signal: 43%). |
| 2 | Star Wars: Episode IV - A New Hope (1977) | … (Collaborative signal: 43%). |
| 3 | Star Wars: Episode V - The Empire Strikes Back (1980) | … (Collaborative signal: 43%). |

**Quality note:** Titles are mainstream, highly relevant CF picks. Explanation mentions only CF despite 31% temporal weight — **limitation** for qualitative chapter.

---

#### Example B — User 0 (higher CF share)

**Weights:** CF **0.48** | CB 0.24 | Temporal 0.26 | Trending 0.02  

**Top-3 (earlier run in logs):** *Frozen Planet (2011)*, *Godfather, The (1972)*, *Matrix, The (1999)* — all CF-template explanations at 48%.

---

#### Example C — User 2

**Weights:** CF **0.47** | CB 0.24 | Temporal 0.27 | Trending 0.02  

**Top-3:** *Monty Python and the Holy Grail (1975)*, *Seven Samurai (1954)*, *Frozen Planet (2011)*.

---

### Missing archetypes **[RUN / extend main.py]**

| Archetype | How to find | Why missing |
|-----------|-------------|-------------|
| **CB-dominant** | User with `max(weights)==cb` | Rare — CF floor + meta-learner favours CF |
| **Temporal-dominant** | User with temporal &gt; 0.45 | Possible (max temporal 0.50 in nb05 sample) |
| **Taste-drifting** | High `get_drift_score(u)` from Temporal agent | Not printed in Step 7 |

**Script idea:** Scan all users for `argmax(weights)` and print top-3 + explanations for one CF-, CB-, and Temporal-dominant user each.

### Qualitative assessment rubric (for Chapter 5)

| Criterion | User 1 example |
|-----------|----------------|
| Relevance | High — canonical well-liked films |
| Diversity | Low — similar blockbuster/classic set |
| Explanation faithfulness | **Partial** — weights multi-agent, text single-agent |
| Transparency | Medium — cites % but not tags or recency |

---

## 5.7 Suggested figures list

| Figure | Content | Source |
|--------|---------|--------|
| Fig 5.1 | Main results bar chart (NDCG@10 all systems) | `outputs/fig_ablation_ndcg.png` or notebook 07 |
| Fig 5.2 | ΔNDCG lollipop vs Full AMARS | `outputs/fig_delta_ndcg.png` |
| Fig 5.3 | CF/CB weight vs n_ratings scatter | `outputs/05_attention_weights.png` |
| Fig 5.4 | NDCG by user segment | **[RUN]** segmentation |
| Fig 5.5 | Standardised fusion coefficients | **[RUN]** coef extract |
| Table 5.1 | Main metrics + CI | `ablation_results.csv` + thesis_baselines |

---

## Quick checklist before submission

- [ ] RQ mapped in chapter opening  
- [ ] Headline sentence in §5.2 first line (honest sign of Δ)  
- [ ] Baselines (a)–(d) all specified  
- [ ] Bootstrap CIs in table  
- [ ] Ablation table with ΔNDCG  
- [ ] Coefficient table from fitted `fusion_agent`  
- [ ] Segment analysis (adjust &lt;5 bucket — empty after filter)  
- [ ] 3–5 worked examples including at least one non-CF-dominant if possible  
- [ ] Limitations cross-reference (`docs/thesis_limitations` content from prior discussion)

---

## Related files

| File | Purpose |
|------|---------|
| `docs/thesis_results.md` | Baselines + main table + LaTeX |
| `docs/thesis_pipeline_walkthrough.md` | End-to-end User 1 walkthrough |
| `outputs/ablation_results.csv` | Point estimates |
| `evaluation/thesis_baselines.py` | CIs + val-tuned hybrid |
| `notebooks/05_fusion_agent_dev.ipynb` | Weight vs density plots |
| `notebooks/07_thesis_figures.ipynb` | Publication figures |
