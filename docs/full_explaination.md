# AMARS — End-to-End Guide (No Code Required)

This document explains the full **Attention-Based Multi-Agent Recommendation System** pipeline: data splits, every agent, what `fit()` does, how fusion/softmax work, and how recommendations are produced at inference time.

---

## Table of contents

1. [Big picture](#1-big-picture)
2. [The dataset](#2-the-dataset)
3. [Preprocessing](#3-preprocessing)
4. [Train, validation, and test — why three splits?](#4-train-validation-and-test--why-three-splits)
5. [The six agents (overview)](#5-the-six-agents-overview)
6. [Agent 1: Collaborative Filtering (CF)](#6-agent-1-collaborative-filtering-cf)
7. [Agent 2: Content-Based (CB)](#7-agent-2-content-based-cb)
8. [Agent 3: Temporal](#8-agent-3-temporal)
9. [Agent 4: Trending](#9-agent-4-trending)
10. [Agent 5: Fusion (Attention)](#10-agent-5-fusion-attention)
11. [Softmax and min-max normalization](#11-softmax-and-min-max-normalization)
12. [Agent 6: Explanation](#12-agent-6-explanation)
13. [Full pipeline step by step](#13-full-pipeline-step-by-step)
14. [Inference vs training — what happens when there is no validation set?](#14-inference-vs-training--what-happens-when-there-is-no-validation-set)
15. [Evaluation metrics](#15-evaluation-metrics)
16. [Ablation study (what gets compared)](#16-ablation-study-what-gets-compared)
17. [Key config settings](#17-key-config-settings)
18. [One-page cheat sheet](#18-one-page-cheat-sheet)

---

## 1. Big picture

**Goal:** Recommend movies a user has not rated yet, that they are likely to enjoy (≥ 4 stars).

**Approach:** Four specialized “expert” agents each score every movie. A **Fusion Agent** learns how much to trust each expert **per user**, blends their scores, and ranks movies. An **Explanation Agent** turns the result into readable text.

```
Raw MovieLens data
       ↓
Preprocess (filter, encode, split)
       ↓
Train 4 scoring agents on TRAIN data
       ↓
Train Fusion meta-learner using VALIDATION data
       ↓
Recommend for TEST users (using TRAIN history + fitted models)
       ↓
Measure quality on TEST (movies user actually rated highly)
```

**Important:** Fusion is the “manager.” It does not recommend movies by itself — it **combines** the four experts.

---

## 2. The dataset

AMARS uses **MovieLens 20M**: ~20 million ratings from ~138k users on ~27k movies.

| File | What it contains | Used by |
|------|------------------|---------|
| `rating.csv` | userId, movieId, rating (0.5–5), timestamp | CF, Temporal, Trending, Fusion, evaluation |
| `movie.csv` | title, genres | Explanations, Trending genre filter |
| `genome_scores.csv` + `genome_tags.csv` | ~1,100 tag scores per movie (Tag Genome) | CB agent, explanations |
| `tag.csv` | Free-text user tags | Optional EDA only (not used in default pipeline) |

**Tag Genome:** Each movie gets a fixed vector of scores like “dark comedy: 0.8”, “time travel: 0.3”. This is the main **content** signal for CB.

**Sparsity:** ~99.5% of possible user–movie pairs have no rating. That is why multiple agents are combined instead of relying on one method.

---

## 3. Preprocessing

Runs in `utils/preprocessor.py` before any agent is trained.

### Step 1 — Filter sparse users and items

- Drop users with fewer than **5** ratings (`MIN_USER_RATINGS`)
- Drop movies with fewer than **10** ratings (`MIN_ITEM_RATINGS`)
- Repeat until stable (removing users can make some movies too sparse, and vice versa)

### Step 2 — Encode IDs

- Map `userId` → `user_idx` (0, 1, 2, …)
- Map `movieId` → `item_idx` (0, 1, 2, …)
- Needed for fast matrix math

### Step 3 — Compute biases

Used by CF and Temporal SVD:

- **μ (global mean):** average rating across everyone
- **User bias b_u:** does this user rate higher or lower than average?
- **Item bias b_i:** is this movie generally rated higher or lower?

Centered rating formula:

```
r_centred = rating - μ - b_u - b_i
```

### Step 4 — Temporal train / val / test split

See next section.

### Step 5 — Genre matrix

One-hot encode movie genres, L2-normalized. Used by Trending to filter “hot” movies to genres the user actually watches.

---

## 4. Train, validation, and test — why three splits?

Each user’s ratings are sorted **by time** (oldest first), then split:

| Split | Default share | Purpose |
|-------|---------------|---------|
| **Train** | 80% | Fit CF, CB, Temporal, Trending |
| **Validation** | 10% | Train Fusion only (pick best expert labels) |
| **Test** | 10% | Final evaluation — never used for training |

### Analogy

- **Train** = textbook the experts study from
- **Validation** = practice exam to teach the **manager** (Fusion) who to listen to
- **Test** = final exam — completely held back until the end

### Why not use train to train Fusion?

CF, CB, and Temporal are **fit on train**. Measuring “who is best” on the same data they learned from is biased. Validation is **later in time** and **held out**, so it gives a fairer signal for which expert generalizes.

### Why not use test to train Fusion?

That would **leak** information into training and make reported test metrics unreliable (overfitting to the test set).

### What uses what (summary)

| Component | Trained on | Labels / evaluation from |
|-----------|------------|--------------------------|
| CF, CB, Temporal, Trending | **Train** | — |
| Fusion meta-learner | **Train** features + **Val** labels | Val MSE per expert |
| Final recommendations | **Train** history at inference | **Test** for metrics |

---

## 5. The six agents (overview)

| Agent | Role | Trained? | Changes recommendations? |
|-------|------|----------|----------------------------|
| **CF** | “People like you liked this” | Yes (SVD on train) | Scores only |
| **CB** | “Matches your taste in tags” | Yes (profiles on train) | Scores only |
| **Temporal** | “Fits your **recent** taste” | Yes (decay-weighted SVD) | Scores only |
| **Trending** | “Unusually hot right now (in your genres)” | Yes (activity counts) | Scores only |
| **Fusion** | Blends the four experts per user | Yes (meta-learner on val) | **Yes — final ranking** |
| **Explanation** | Human-readable reason | No (templates) | No |

---

## 6. Agent 1: Collaborative Filtering (CF)

**File:** `agents/cf_agent.py`

### Idea

People who rated movies similarly to you in the past probably share taste with you now.

### What `fit()` does

1. Build a sparse **user × movie** matrix from **train** ratings only
2. **Center** each rating: subtract global mean and user/item biases
3. Run **truncated SVD** (matrix factorization) with **k = 50** latent factors
4. Each user gets a vector **U_u**, each movie a vector **V_i**

### Prediction formula

```
predicted_rating = μ + b_u + b_i + (U_u · V_i)
```

Output is star-like (roughly 1–5 scale).

### `predict(user, items)`

Returns predicted ratings for all movies (or a specified subset).

### `confidence(user)`

L2 norm (length) of the user’s latent vector **U_u**.

**Meaning:** stronger vector → CF has a more reliable signal for this user.

**Used by:** Fusion as input feature #4.

### Strengths / weaknesses

- **Strong:** users with enough rating history
- **Weak:** brand-new users (cold start)

---

## 7. Agent 2: Content-Based (CB)

**File:** `agents/cb_agent.py`

### Idea

Recommend movies whose **themes and tags** match movies you already liked — even if few other users share your history.

### What `fit()` does

1. Load **Tag Genome matrix**: each movie = ~1,100 tag scores (L2-normalized)
2. For each user in **train**, build a **taste profile**:
   - Take every movie they rated
   - Weight by `max(rating - μ, 0.1)` — higher ratings count more
   - Average the movie tag vectors → one profile vector **P_u**
   - L2-normalize the profile

### `predict(user, items)`

**Cosine similarity** between user profile and each movie’s tag vector. Because both are normalized, this is just a **dot product**.

Output is **not** stars — it is a similarity score (often roughly -1 to +1).

### Cold start

If the user has no profile → all scores are **0**.

### `confidence(user)`

L2 norm of the profile vector. Used by Fusion as feature #5.

### Extra helpers (for explanations)

- `top_tags(user)` — tags that best describe the user’s taste
- `top_item_tags(movie)` — tags that best describe a specific movie

---

## 8. Agent 3: Temporal

**File:** `agents/temporal_agent.py`

### Idea

Your **recent** ratings should matter more than ratings from years ago. Tastes drift over time.

### What `fit()` does

Same SVD structure as CF, but each training rating is multiplied by a **time decay weight**:

```
w(t) = exp(-λ × days_since_rating / 365)
```

With λ = 0.5, ratings lose roughly half their weight after ~1.4 years.

Also computes per user:

- **Recency score:** fraction of ratings in the last 90 days → Fusion feature #6
- **Drift score:** how much recent taste differs from all-time taste (for analysis)

### `predict(user, items)`

Same formula as CF (μ + biases + dot product), but factors were learned from **decay-weighted** data.

### Output

Star-like predicted ratings (similar scale to CF).

---

## 9. Agent 4: Trending

**File:** `agents/trending_agent.py`

### Idea

Surface movies getting **unusually high activity recently** — but only in genres you tend to watch.

### What `fit()` does

1. For each movie, count ratings in the **last 90 days**
2. Compare to historical average activity per 90-day window:

```
trend_score = recent_count / (avg_per_window + ε)
```

- Score > 1.0 → hotter than usual
- Score > 2.0 → strong momentum

3. Build per-user **genre profiles** (rating-weighted average of genre vectors)

### `predict(user, items)`

Return trend scores, but **zero out** movies whose genres do not match the user (cosine similarity below threshold).

### Output

**Buzz / momentum** score — not a star prediction.

### Note for Fusion

Trending is **not** trained as a “winner” class in the meta-learner (its scores are not comparable to star ratings). At inference it gets a small **fixed prior** weight instead.

---

## 10. Agent 5: Fusion (Attention)

**File:** `agents/fusion_agent.py`

This is the **core AMARS innovation**: dynamic, per-user weighting of the four experts.

### Two phases: training (`fit`) and inference (`get_weights` + `fuse`)

---

### Phase A — `fit()` — learning the manager

**Inputs:** `train_df`, `val_df`, and the already-fitted CF, CB, Temporal agents.

#### Step 1: Build user feature matrix (from TRAIN)

For every user, extract **7 numbers**:

| # | Feature | Meaning |
|---|---------|---------|
| 1 | log(1 + n_ratings) | How active is this user? |
| 2 | mean_rating | Generous or harsh rater? |
| 3 | std_rating | How varied are their ratings? |
| 4 | cf_confidence | CF signal strength (‖U_u‖) |
| 5 | cb_confidence | CB signal strength (‖P_u‖) |
| 6 | recency_score | Share of ratings in last 90 days |
| 7 | cf_cb_ratio | CF confidence ÷ CB confidence |

Features are **standardized** (zero mean, unit variance) before training.

#### Step 2: Create labels (from VALIDATION)

For each user, look at their **validation** ratings (movies + true stars):

1. Each expert predicts those movies
2. Compute **MSE** (mean squared error) vs true stars for CF, CB, Temporal
3. **CB special case:** cosine scores are mapped to [1, 5] before MSE (`FUSION_CB_SCALE_TO_RATINGS`) so they can be compared fairly to stars
4. **Winner label:** whichever expert has **lowest MSE** → 0=CF, 1=CB, 2=Temporal

Trending is **not** included in winner selection (not comparable to star ratings).

#### Step 3: Train logistic regression

- **Input:** 7 user features
- **Output:** predicted class (CF / CB / Temporal)
- **Model:** multinomial logistic regression with L2 regularization (`FUSION_C = 0.3`)

The model learns patterns like:

*“Users with many ratings and high CF confidence → CF usually wins on validation.”*

After `fit()`, the fusion agent is **saved in memory** (`self.clf`, `self.scaler`). No validation needed again.

---

### Phase B — `get_weights()` — how much to trust each expert (inference)

**Inputs:** one `user_idx`, `train_df` (their history), fitted CF/CB/Temporal.

**No validation data used.**

1. Extract the same **7 features** from **train** history
2. Scale features with the fitted scaler
3. Run `predict_proba()` → raw probabilities for CF / CB / Temporal
4. Apply **softmax** with temperature (see Section 11)
5. Reserve a small fixed share for **Trending** (`FUSION_TRENDING_PRIOR`, default 2%)
6. Apply **safety rules:**
   - Cap trending at max 5%
   - Floor CF at minimum 25%
   - Floor CB at minimum 25%
7. Renormalize so weights sum to **1.0**

**Returns:** e.g. `{ cf: 0.55, cb: 0.28, temporal: 0.15, trending: 0.02 }`

---

### Phase C — `fuse()` — combine expert scores into one ranking

**Inputs:** user, train_df, all four scoring agents, optional item list.

#### Step 1: Get scores from each expert

Each agent calls `predict(user)` for all movies (or a subset).

#### Step 2: Min-max normalize per user

Each expert’s score list is rescaled to **[0, 1]** for that user:

- Lowest movie → 0
- Highest movie → 1

**Why?** CF outputs ~1–5 stars, CB outputs similarity, Trending outputs buzz ratios. Normalization puts them on a **common scale** before blending.

#### Step 3: Weighted sum

```
fused_score(movie) = w_cf × norm_cf
                   + w_cb × norm_cb
                   + w_temporal × norm_temporal
                   + w_trending × norm_trending
```

Weights `w_*` come from `get_weights()`.

#### Step 4: Return fused score vector

One score per movie. Higher = better recommendation.

#### Blend modes (`FUSION_BLEND_MODE` in config)

| Mode | Behavior |
|------|----------|
| `four_agent` | Full 4-way blend (original) |
| `no_trending` | No trending scores; temporal capped (often best in ablation) |
| `hybrid` | Fixed 50% CF + 50% CB only |
| `hybrid_learned` | Learned CF/CB weights only |

Default in config: **`no_trending`**.

---

## 11. Softmax and min-max normalization

**File:** `utils/normaliser.py`

### Min-max normalization

```
norm(x) = (x - min) / (max - min)
```

Applied **separately** to each expert’s scores for one user.

**Analogy:** Four judges score restaurants on different scales. You rescale each judge’s scores to 0–10 before combining.

**Caveat:** A weak/noisy signal gets stretched to full 0–1 range just like a strong signal, which can sometimes hurt ranking quality.

---

### Softmax

Turns raw scores into **probabilities that sum to 1**:

```
softmax(x_i) = exp(x_i / T) / Σ exp(x_j / T)
```

**T = temperature** (`SOFTMAX_TEMPERATURE`, default 0.8):

- **Lower T** → sharper weights (one expert dominates, e.g. 70% / 15% / 15%)
- **Higher T** → softer weights (more even split, e.g. 40% / 35% / 25%)

**Analogy:** Raw scores are “votes.” Softmax converts them into a **trust budget** that always totals 100%.

**Why not use raw probabilities directly?** Softmax with temperature gives controlled, decisive blending — the “attention” over agents.

---

## 12. Agent 6: Explanation

**File:** `agents/explanation_agent.py`

### Idea

Tell the user **why** a movie was recommended. Does **not** change the ranking.

### No `fit()` — no training

Uses templates + data from Fusion and CB.

### `explain(user, movie, fusion_weights, ...)`

1. Find **dominant** agent (highest weight)
2. Pick a template:
   - **CF:** “Users with similar taste rated this highly…”
   - **CB:** “Matches your taste for tags X, Y, Z…”
   - **Temporal:** “Fits your recent preferences…”
   - **Trending:** “Gaining traction (2.4× usual activity)…”
3. Include weight percentages in the text

---

## 13. Full pipeline step by step

This matches `main.py`.

```
STEP 1 — Load raw MovieLens files
         ratings, movies, genome scores/tags

STEP 2 — Preprocess
         filter → encode → biases → temporal split → genre matrix
         Output: train_df, val_df, test_df, μ, biases, genome_matrix

STEP 3 — Build Tag Genome matrix
         movies × tags, L2-normalized

STEP 4 — Fit agents (all on train_df only, except Fusion uses val_df for labels)
         ├── CFAgent.fit(train_df, ...)
         ├── CBAgent.fit(train_df, genome_matrix, μ)
         ├── TemporalAgent.fit(train_df, ...)
         ├── TrendingAgent.fit(train_df, genre_matrix)
         ├── FusionAgent.fit(train_df, val_df, cf, cb, temporal)  ← uses VAL
         └── ExplanationAgent (no fit — just tag labels)

STEP 5 — Evaluate on test set
         For each test user:
           fused = fusion_agent.fuse(user, train_df, all agents)
           Mask movies already seen in train
           Top-K = argsort(fused)[:K]
         Compare to test movies rated ≥ 4★

STEP 6 — Ablation study
         Same test users, different configs (CF only, fixed blend, etc.)

STEP 7 — Sample explanations
         Print weights + explanation text for a few users
```

---

## 14. Inference vs training — what happens when there is no validation set?

**Validation exists only to train Fusion once, offline.**

At recommendation time (in production or on the test set):

```
User's rating history (train_df)
        ↓
7 features extracted
        ↓
Trained logistic regression → probabilities
        ↓
Softmax + trending prior + floors/caps → weights
        ↓
Four agents score all movies → min-max normalize
        ↓
fuse() → final scores → top-K
```

**You never need validation at inference.** The meta-learner already learned:

*“Given these user features, trust these experts in these proportions.”*

In a live app:

- Train offline periodically on historical data (with train/val split)
- Ship fitted agents + fusion model
- For each request: use the user’s **current history** as features → recommend

---

## 15. Evaluation metrics

**File:** `evaluation/metrics.py`

A test movie is **relevant** if the user rated it **≥ 4.0** stars (`RELEVANCE_THRESHOLD`).

| Metric | Plain English |
|--------|---------------|
| **Precision@K** | Of your top-K recommendations, how many were actually liked? |
| **Recall@K** | Of all movies the user liked in test, how many did you surface in top-K? |
| **NDCG@K** | Are liked movies ranked **near the top** (not just anywhere in the list)? |
| **Coverage** | What fraction of the catalogue appears in anyone’s recommendations? |

Default K = **10**.

---

## 16. Ablation study (what gets compared)

**File:** `evaluation/ablation.py`

| Configuration | What it tests |
|---------------|---------------|
| **Full AMARS** | All agents + learned fusion |
| **CF only** | Single expert baseline |
| **CB only** | Single expert baseline |
| **CF+CB fixed blend** | 50/50 mix, **no** learned attention |
| **AMARS – Temporal** | Fusion without temporal scores |
| **AMARS – Trending** | Fusion without trending scores |

**Key research question:** Does **learned per-user attention** beat a **fixed** CF+CB blend?

---

## 17. Key config settings

**File:** `config.py`

| Setting | Default | Meaning |
|---------|---------|---------|
| `TRAIN_RATIO` / `VAL_RATIO` | 0.80 / 0.10 | Temporal split (test = remainder) |
| `SVD_FACTORS` | 50 | Latent dimensions for CF/Temporal |
| `DECAY_LAMBDA` | 0.5 | Temporal decay speed |
| `RECENCY_DAYS` | 90 | “Recent” window |
| `WINDOW_DAYS` | 90 | Trending window |
| `SOFTMAX_TEMPERATURE` | 0.8 | Fusion weight sharpness |
| `FUSION_TRENDING_PRIOR` | 0.02 | Fixed trending share |
| `FUSION_MIN_CF_WEIGHT` | 0.25 | Minimum CF weight |
| `FUSION_MIN_CB_WEIGHT` | 0.25 | Minimum CB weight |
| `FUSION_BLEND_MODE` | `no_trending` | How fuse() combines scores |
| `K` | 10 | Top-K for metrics |
| `RELEVANCE_THRESHOLD` | 4.0 | “Liked” cutoff |

---

## 18. One-page cheat sheet

### Data splits

- **Train (80%):** fit all scoring agents; user features for fusion at inference
- **Val (10%):** label which expert wins → train fusion meta-learner
- **Test (10%):** final metrics only

### Four experts

| Agent | Signal | Score type |
|-------|--------|------------|
| CF | Similar users | ~Stars |
| CB | Tag similarity | Similarity |
| Temporal | Recent taste | ~Stars |
| Trending | Recent buzz | Momentum ratio |

### Fusion in three lines

1. **fit:** Learn “for users like X, expert Y wins on validation”
2. **get_weights:** Apply learned rule → softmax → trust percentages
3. **fuse:** Normalize expert scores → weighted average → final ranking

### What runs at inference

`train_df` + fitted agents + fitted fusion → **no validation**

### Explanation

Dominant weight → template sentence. Does not affect ranking.

---

## Further reading in this repo

| Topic | Location |
|-------|----------|
| Agent overview | `README.md` |
| Why fusion can score below CF/CB | `docs/WHY_FUSION_SCORED_LOWER_THAN_CF_CB.md` |
| CB explained simply | `explanation.md` |
| Pipeline entry point | `main.py` |
| Thesis figures | `notebooks/07_thesis_figures.ipynb` |
