# AMARS — End-to-End Pipeline & Single-User Walkthrough

This document synthesises the implemented AMARS pipeline for the thesis report: data processing, four scoring experts, fusion meta-learner, explanation agent, and a **worked example** tracing one user from raw MovieLens rows to top-10 recommendations and explanations.

All numbers below come from a **completed `main.py` run** on MovieLens 20M (filtered catalogue, final tuned `config.py`).

---

## Figure 4.1 — System flow (raw data → recommendations + explanations)

```mermaid
flowchart TB
    subgraph INPUT["① Raw input"]
        R[rating.csv<br/>20,000,263 ratings]
        M[movie.csv<br/>26,744 movies]
        G[genome_scores.csv<br/>11.7M tag rows]
    end

    subgraph PREP["② Preprocessing"]
        F[Filter users ≥5 ratings<br/>movies ≥10 ratings]
        E[Encode user_idx / item_idx<br/>Compute μ, biases]
        S[Temporal split per user<br/>80% train / 10% val / 10% test]
        GV[Genre matrix for trending]
    end

    subgraph GENOME["③ Tag Genome"]
        GM[Dense matrix<br/>15,451 × 1,128 L2-normalised]
    end

    subgraph TRAIN["④ Fit experts (train split only)"]
        CF[CF Agent<br/>SVD k=50]
        CB[CB Agent<br/>user tag profiles]
        TE[Temporal Agent<br/>decay-weighted SVD]
        TR[Trending Agent<br/>90-day momentum]
    end

    subgraph FUSION["⑤ Fusion (train features + val labels)"]
        FE[7 user-context features]
        ML[Logistic meta-learner<br/>label = lowest val MSE expert]
        W[Softmax weights<br/>CF / CB / Temporal / Trending]
    end

    subgraph INFER["⑥ Inference (per user u)"]
        P1[CF predict → score vector]
        P2[CB predict → cosine vector]
        P3[Temporal predict → score vector]
        P4[Trending predict → momentum vector]
        N[Min-max normalise each vector]
        BL[Weighted blend<br/>mode: no_trending]
        MASK[Mask seen items → −∞]
        TOP[Top-10 by fused score]
    end

    subgraph OUT["⑦ Output"]
        REC[Ranked movie list]
        EXP[Template explanations<br/>dominant-agent narrative]
    end

    R --> F
    M --> F
    M --> GV
    F --> E --> S
    G --> GM
    S --> CF & CB & TE & TR
    GM --> CB
    GV --> TR
    S --> FE
    CF & CB & TE --> FE
    FE --> ML
    S --> ML
    CF & CB & TE --> ML
    ML --> W

    W --> BL
    CF --> P1 --> N
    CB --> P2 --> N
    TE --> P3 --> N
    TR --> P4 --> N
    N --> BL --> MASK --> TOP --> REC
    W --> EXP
    REC --> EXP
```

**Caption (for thesis):** *Figure 4.1 — AMARS pipeline. Preprocessing and expert training use the chronological train split. The fusion meta-learner uses train features and validation labels. At inference, each expert scores the full catalogue; scores are normalised, blended, filtered for already-seen items, and ranked. Explanations are generated post-hoc from fusion weights.*

---

## 4.1 Dataset and preprocessing (actual run)

| Stage | Users | Movies | Ratings |
|-------|-------|--------|---------|
| Raw | 138,493 | 26,744 | 20,000,263 |
| After filter (≥5 user, ≥10 item) | 138,493 | 15,451 | 19,964,833 |
| Train / val / test | — | — | 15,917,425 / 1,938,343 / 2,109,065 |

- **Ratings retained:** 99.82% (42.2% of movies dropped as long-tail).
- **Split:** Per-user chronological (no random shuffle).
- **Genome matrix:** (15,451 × 1,128), float32, ~70 MB, row L2-normalised.
- **CF rating matrix (conceptual):** 138,493 × 15,451 sparse CSR.

---

## 4.2 Scoring experts (summary)

| Agent | Signal | Training | Output scale |
|-------|--------|----------|--------------|
| **CF** | Collaborative | Bias-centred SVD, k=50, SciPy `svds` CPU | Star-like ratings |
| **CB** | Tag Genome | Rating-weighted tag profiles; cosine = dot product | Similarity [−1, 1] |
| **Temporal** | Recency | Decay λ=0.5, half-life ≈1.4 yr; SVD k=50 | Star-like ratings |
| **Trending** | Buzz | 90-day window; genre filter (sim ≥ 0.1) | Momentum ratio |

**Trending run stats:** max score 82.06×; 4,886 items with score > 1.0.

**Hyperparameter honesty:** k=50 and λ=0.5 were fixed by convention/interpretability; CF validated with val RMSE=0.8232 (dev notebook), not a full NDCG grid search.

---

## 4.3 Fusion meta-learner (summary)

**Features (7, from train only):** log(1+n_ratings), mean_rating, std_rating, cf_confidence, cb_confidence, recency_score, cf_cb_ratio.

**Labels (from val):** argmin MSE among CF, CB (cosine scaled to [1,5]), Temporal. Trending not trained as a class.

**Classifier:** Multinomial logistic regression, C=0.3, trained on 138,493 users. In-sample accuracy: **0.639**.

**Inference weights:** Softmax (T=0.8) → 2% trending prior → floors (CF≥25%, CB≥25%) → cap trending≤5%.

**Blend mode:** `no_trending` — trending scores excluded from blend; temporal capped at 10% in score mix.

---

## 4.4 Explanation agent (summary)

Template-based, no extra ML. Picks `dominant = max(fusion_weights)` and emits one of four sentence patterns. **No mixed-agent narrative** even when weights are balanced.

---

## 4.5 Worked example — User 1 through the full system

We trace **User 1** (`user_idx = 1`) through inference. This user appears in the final `main.py` sample output (Step 7).

### Step A — Raw data in

User 1 enters the system as rows in `rating.csv`:

```
userId, movieId, rating, timestamp
1,      260,     4.0,    1217897791
1,      1196,    5.0,    ...
... (many more rows)
```

After global preprocessing, User 1 has:

- Encoded id: `user_idx = 1`
- Only movies in the filtered catalogue (15,451 items)
- Ratings partitioned in time:
  - **Train** — used to fit all experts and build fusion features
  - **Val** — used only to label which expert wins for User 1 in fusion training
  - **Test** — held out for system-wide NDCG evaluation (not used for User 1’s personal weights at inference)

### Step B — Expert models (already fitted on train)

For User 1, each expert produces one score per catalogue item:

| Expert | What happens for User 1 |
|--------|-------------------------|
| **CF** | \(\hat{r} = \mu + b_u + b_i + U_1 \cdot V_i\) for all 15,451 items |
| **CB** | Dot product of User 1’s tag profile with each movie’s 1,128-d genome vector |
| **Temporal** | Same structure as CF but factors learned from decay-weighted history |
| **Trending** | Global momentum scores; items with genre mismatch to User 1 zeroed out |

Each vector has length **15,451**.

### Step C — Fusion weights for User 1

`FusionAgent.get_weights(1, train_df, ...)`:

1. Extract 7 features from User 1’s **train** ratings + agent confidences.
2. Standardise → logistic regression → class probabilities.
3. Softmax + trending prior + floors/caps.

**Actual weights (final run):**

| CF | CB | Temporal | Trending |
|----|-----|----------|----------|
| 0.43 | 0.24 | 0.31 | 0.02 |

CF is highest → explanations will use the **collaborative template**.

### Step D — Score fusion

`FusionAgent.fuse(1, ...)` (`no_trending` mode):

1. **Min-max normalise** CF, CB, Temporal score vectors to [0, 1] per user.
2. Redistribute trending weight 50/50 to CF and CB; cap temporal blend at 10%; excess temporal mass → CF/CB.
3. Compute fused score per item:

   \[
   \text{fused}(i) = w'_{cf}\cdot\text{normCF}_i + w'_{cb}\cdot\text{normCB}_i + w'_{temp}\cdot\text{normTemp}_i
   \]

4. Set **seen items** (movies User 1 rated in train) to **−∞**.
5. **Argsort** descending → take **top K = 10**.

### Step E — Top-10 recommendations out

`main.py` stores `recommendations[1] = top 10 item_idx` (K=10 from `config.py`). Step 7 prints the **top 3** for brevity; the full list has 10 items.

**Logged top-3 for User 1 (final run):**

| Rank | Movie |
|------|-------|
| 1 | Shawshank Redemption, The (1994) |
| 2 | Star Wars: Episode IV - A New Hope (1977) |
| 3 | Star Wars: Episode V - The Empire Strikes Back (1980) |

*(Ranks 4–10 follow the same fused ranking; re-run `main.py` or inspect `recommendations[1]` to list all ten titles.)*

### Step F — Explanations out

For each recommended item, `ExplanationAgent.explain(1, item_idx, weights, ...)`:

- Dominant agent = **CF** (weight 0.43 > 0.31 temporal > 0.24 CB).
- Template fills in movie title + collaborative weight %.

**Sample outputs (verbatim from final run):**

> **[Shawshank Redemption, The (1994)]**  
> Recommended because users who share your rating history also rated 'Shawshank Redemption, The (1994)' highly (Collaborative signal: 43%).

> **[Star Wars: Episode IV - A New Hope (1977)]**  
> Recommended because users who share your rating history also rated 'Star Wars: Episode IV - A New Hope (1977)' highly (Collaborative signal: 43%).

> **[Star Wars: Episode V - The Empire Strikes Back (1980)]**  
> Recommended because users who share your rating history also rated 'Star Wars: Episode V - The Empire Strikes Back (1980)' highly (Collaborative signal: 43%).

**Note:** All three share the same template because weights are per-user, not per-item. CB tags and temporal recency are **not** mentioned despite 24–31% weight on those experts — a transparency limitation for Chapter 5 qualitative discussion.

---

## 4.6 System-wide evaluation (context for User 1)

User 1 is one of **138,493** test users. Aggregate metrics on the final run:

| Metric | Full AMARS |
|--------|------------|
| Precision@10 | 0.0261 |
| Recall@10 | 0.0443 |
| **NDCG@10** | **0.0438** |
| Coverage | 0.0454 |
| Users evaluated | 131,278 |

**Ablation (NDCG@10):**

| Configuration | NDCG@10 |
|---------------|---------|
| Full AMARS | 0.0438 |
| CF+CB fixed blend | **0.0448** |
| CF only | 0.0156 |
| CB only | 0.0140 |
| AMARS without Temporal* | 0.0415 |
| AMARS without Trending* | 0.0395 |

\*Ablation labels in code: “AMARS – Temporal” = without Temporal; “AMARS – Trending” = without Trending.

**Pipeline runtime:** ~17,402 s (~4.8 h) on development hardware (dominated by per-user recommendation generation, not SVD).

---

## 4.7 ASCII flow (one user, inference only)

```
User 1 train history ──► 7 fusion features ──► weights {CF:0.43, CB:0.24, Temp:0.31, Tr:0.02}
                              │
         ┌────────────────────┼────────────────────┐
         ▼                    ▼                    ▼
    CF scores[15451]    CB scores[15451]    Temporal scores[15451]
         │                    │                    │
         └──────── min-max per user ──────────────┘
                              │
                    weighted sum (no_trending blend)
                              │
                    mask seen train items → −∞
                              │
                    sort → top 10 item_idx
                              │
              map to titles + template explanations
                              │
                              ▼
         [Shawshank …], [Star Wars IV …], … + CF-dominant text
```

---

## 4.8 Deviations from proposal / limitations

| Topic | Actual implementation |
|-------|----------------------|
| Attention | Logistic regression + softmax weights, not Transformer attention |
| Hyperparameter tuning | Fixed k, λ, ε; no full validation grids |
| Fusion objective | Trained on val MSE; evaluated on test NDCG@10 |
| vs fixed CF+CB | Learned fusion slightly below 50/50 blend on final NDCG |
| Explanations | Single dominant agent; no mixed narrative |
| Trending in blend | Excluded in production `no_trending` mode |
| Cross-validation | Single temporal hold-out, not k-fold |

---

## 4.9 One-paragraph summary (for abstract / conclusion)

*MovieLens 20M ratings are filtered, encoded, and split chronologically per user. Four experts — collaborative SVD, Tag Genome content matching, exponential-decay temporal SVD, and rolling trending momentum — each score the catalogue for a given user. A logistic meta-learner assigns per-user softmax weights from seven context features, trained on which expert minimises validation MSE. Scores are min–max normalised and blended; seen items are removed; the top 10 unseen movies are recommended. For User 1, fusion weights favour CF (43%), producing collaborative template explanations for titles such as The Shawshank Redemption and Star Wars. Full-system NDCG@10 reaches 0.0438 on the test split.*

---

## Related files

| File | Role |
|------|------|
| `main.py` | Full pipeline entry point |
| `config.py` | All hyperparameters |
| `agents/*.py` | Six agents |
| `utils/preprocessor.py` | Filter, encode, split |
| `outputs/ablation_results.csv` | Final ablation table |
| `docs/full_explaination.md` | Extended technical guide |
