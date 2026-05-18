# AMARS — Agent Documentation

This document explains **what each agent does** in plain language. The project combines several recommendation “experts” and blends them with a learned **fusion** layer. Explanations for users are generated separately.

---

## Big picture

1. **Data** is loaded (MovieLens ratings, movies, Tag Genome), filtered, and split into train / validation / test.
2. **Four scoring agents** each produce a score for every movie (for a given user): how much that user might like that movie — or how “relevant” / “hot” it is, depending on the agent.
3. The **Fusion Agent** learns **how much to trust each expert** for each user, then combines their scores into one final ranking.
4. The **Explanation Agent** turns numbers into short text (which expert dominated, tags, trending, etc.). It does **not** change recommendations.

The main script that wires everything together is `main.py`.

---

## 1. Collaborative Filtering (CF) Agent (`agents/cf_agent.py`)

### Idea in one sentence

*“People who rated movies similarly to you in the past probably like similar things now.”*

### What it does

- Builds a large **user × movie** table from training ratings.
- Subtracts **global average** and **per-user** and **per-movie biases** so the model focuses on patterns beyond “this user rates high” and “this movie is popular.”
- Runs **truncated SVD** (matrix factorisation): each user and each movie gets a short vector of **latent factors** (hidden taste dimensions). The predicted rating is roughly: global mean + biases + dot product of user vector and movie vector.

### Output

- For a user, `predict(user)` returns a **predicted rating** for every movie (same scale as real ratings, roughly 1–5).

### Why it matters

- Strong when a user has enough history: the model finds **collaborative** patterns (“users like you”).
- Weak for brand-new users with almost no ratings (cold start).

### Extra: “confidence”

- `confidence(user)` is the **length** (L2 norm) of that user’s latent vector. It is used as a **hint** for the Fusion Agent: a larger norm often means a stronger, more reliable CF signal for that user.

---

## 2. Content-Based (CB) Agent (`agents/cb_agent.py`)

### Idea in one sentence

*“Recommend movies whose **tags and themes** match the kinds of movies you already liked.”*

### What it does

- Each movie has a **Tag Genome** vector: thousands of pre-computed scores saying how strongly each tag applies (e.g. “dark”, “humorous”).
- For each user, it builds a **profile vector**: a weighted average of the genome vectors of movies they rated, where higher ratings (above the global mean) count more. The profile is normalised so comparisons are fair.
- Scores a movie for that user as **cosine similarity** between the user profile and the movie’s genome vector. Because vectors are length-normalised, this is a **dot product**.

### Output

- Similarity scores per movie (not the same scale as 1–5 stars; higher = more similar taste to content they liked).

### Why it matters

- Good when **collaborative** signal is thin: content still describes the movie.
- Can surface items that are **semantically** aligned even if few people co-rated them with this user.

### Cold start

- If a user has no profile yet, scores are **zeros** (neutral).

### Extra: “confidence” and tags

- `confidence(user)` is the norm of the profile (used by Fusion).
- `top_tags` / `top_item_tags` support the Explanation Agent (e.g. “atmospheric”, “thought-provoking”).

---

## 3. Temporal Agent (`agents/temporal_agent.py`)

### Idea in one sentence

*“Your **recent** ratings should matter more than ratings from years ago.”*

### What it does

- Like CF, it builds a user × movie matrix and runs SVD — but each training rating is **multiplied by a time decay weight**: older ratings count less, newer ratings count more (exponential decay by days since the rating, relative to the latest time in the training set).
- So the latent factors reflect **evolving taste**, not only lifetime average behaviour.

### Output

- Again **predicted rating**-style scores per movie (same bias + dot-product structure as CF, but factors were learned from decay-weighted data).

### Why it matters

- Useful when tastes **drift** (e.g. genre phases, life stages).
- The agent also tracks **recency**: what fraction of a user’s ratings fell in a recent window (e.g. last 90 days), and a **drift** score comparing “all-time” vs “recent” direction in factor space. Those feed into Fusion features / intuition.

---

## 4. Trending Agent (`agents/trending_agent.py`)

### Idea in one sentence

*“Surface movies that are **unusually active** right now — but still in genres you tend to watch.”*

### What it does

- For each movie, compares **how many ratings it got recently** (e.g. last 90 days) to its **historical average** activity per window. A ratio above 1 means “hotter than usual.”
- When scoring for a **specific user**, it **zeros out** movies whose **genre vector** is too different from that user’s genre preference (built from their rated movies). So it is not only “globally trending” but **filtered by taste**.

### Output

- A **trend strength** per movie (not a 1–5 star prediction). Higher = more momentum in the recent window, subject to genre filter.

### Why it matters

- Captures **short-term buzz** that pure CF/CB might miss.
- Helps when long-term personal signal is weak but “what’s on fire now” in your genres is useful.

---

## 5. Fusion (Attention) Agent — the AMARS combiner (`agents/fusion_agent.py`)

### Idea in one sentence

*“For **each user**, decide how much to listen to CF, CB, Temporal, and Trending — then blend their scores.”*

### What it does (step by step)

1. **User context features** (7 numbers per user), e.g.:
   - How many ratings they have (log scale).
   - Mean and spread of their ratings.
   - CF and CB “confidence” (how strong their latent profile / content profile is).
   - How much of their activity is **recent**.
   - Ratio of CF confidence to CB confidence.

2. **Training the meta-model**  
   On the **validation** split, for each user it measures which of **CF, CB, or Temporal** gets **lowest MSE** vs true stars on that user’s validation items. CB cosine scores are mapped to **[1, 5]** for that comparison when `FUSION_CB_SCALE_TO_RATINGS` is on (see `config.py`). **Trending** is not trained as a fourth “winner” class; a small fixed **trending prior** is added at inference instead.

3. **At recommendation time**  
   The classifier outputs probabilities over **CF / CB / Temporal**; a **softmax with temperature** sharpens them. **Trending** gets a reserved share (`FUSION_TRENDING_PRIOR`), capped by `FUSION_MAX_TRENDING_WEIGHT`, with optional **minimum** weights on CF and CB so baselines are not wiped out.

4. **Fusion formula**  
   For each movie, it takes each expert’s score vector, **min–max normalises** it for that user (so different scales don’t break the sum), then:

   **fused_score = w_cf × norm(CF) + w_cb × norm(CB) + w_temporal × norm(Temporal) + w_trending × norm(Trending)**

### Output

- One vector of **combined scores** per user over all movies. `main.py` then masks already-seen movies and picks the top‑K.

### Why this is “AMARS” in code terms

- AMARS here is **not** a sixth separate model: it is this **dynamic weighting + blend** of the four agents above.

### Implementation note (for researchers)

- Fusion is trained on **rating prediction error** (MSE), while evaluation often uses **ranking** metrics (Precision@K, NDCG). Those goals are related but not identical; tuning fusion for ranking can behave differently than tuning for MSE.
- **Mitigations in code:** `config.py` keys `FUSION_CB_SCALE_TO_RATINGS`, `FUSION_TRAIN_THREE_CLASSES`, `FUSION_TRENDING_PRIOR`, caps and floors — see `docs/WHY_FUSION_SCORED_LOWER_THAN_CF_CB.md`.

---

## 6. Explanation Agent (`agents/explanation_agent.py`)

### Idea in one sentence

*“Turn the fusion weights and tag/genre data into a **short human-readable reason**.”*

### What it does

- **No extra machine learning.** It looks at which weight (`cf`, `cb`, `temporal`, `trending`) is **largest** and picks a template sentence.
- For content-heavy explanations it uses **top tags** from the genome for that movie.
- For trending it can mention **momentum** and a top genre.

### Output

- Strings like: collaborative vs content vs temporal vs trending explanations (see docstring examples in the file).

### Why it matters

- Transparency and user trust; it does **not** change the ranked list.

---

## How the pieces connect (quick reference)

| Agent        | Main signal                         | Typical score meaning        |
|-------------|--------------------------------------|------------------------------|
| CF          | Similar users’ ratings               | Predicted star rating        |
| CB          | Tag genome vs your taste profile     | Content similarity           |
| Temporal    | Recency-weighted collaborative       | Predicted star rating        |
| Trending    | Recent activity vs baseline + genre| “Buzz” / momentum            |
| Fusion      | Learned weights + blend              | Single fused score per item |
| Explanation | Templates + tags/genres            | Text only                    |

---

## Where to read next

- **Pipeline order**: `main.py`
- **Data prep**: `utils/preprocessor.py`, `utils/data_loader.py`
- **Settings**: `config.py`
- **Metrics & ablations**: `evaluation/metrics.py`, `evaluation/ablation.py`
- **Why fusion can score below CF/CB (simple language)**: `docs/WHY_FUSION_SCORED_LOWER_THAN_CF_CB.md`

If you change how agents score or how fusion trains, re-run the full pipeline so train → fusion → evaluation stay consistent.
