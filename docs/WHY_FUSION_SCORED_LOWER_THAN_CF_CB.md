# Why Full AMARS Scored Lower Than CF and CB (Simple Guide)

This note explains **in easy words** why the **Fusion** step (and sometimes **Trending**) can make final scores **worse** than using **CF alone** or a **simple CF + CB mix** — even though the idea of combining experts is good.

---

## The short story

- **CF** and **CB** each give you a clear signal: “similar users” or “similar movie tags.”
- **Fusion** tries to **mix** four signals (CF, CB, Temporal, Trending) with **learned weights**.
- When the mix is trained or built in a way that **does not match** how we **measure success** (top‑10 hits), the mix can **hurt** instead of help.
- **Trending** counts “how busy a movie is lately,” which is **not the same** as “you will rate it high” — so blending it badly can also drag scores down.

---

## Part 1 — Fusion agent (the main place things go wrong)

### 1. We train for one thing, but we test for another

- **Training fusion:** the code mostly cares about **prediction error on star ratings** (how close predicted stars are to real stars on the validation set).
- **Testing:** we care about **whether the top 10 movies contain movies you actually liked** (Precision, NDCG, etc.).

Those are **related but not the same**.  
An expert can be “okay at guessing stars” but **bad at ordering** the list so your favorites land in the top 10 — or the opposite.  
So the fusion layer can learn weights that are **reasonable for stars** but **bad for ranking**.

**Simple analogy:** You pick a teammate who is good at guessing your test score, but you actually needed someone who is good at **ordering** which chapters to study first.

---

### 2. CB scores are not “stars” — but fusion still compares them to stars

- **CF** and **Temporal** outputs are in **rating-like** numbers (around 1–5).
- **CB** outputs **similarity** between “your taste profile” and “movie tags” — more like a **match score** (often between about -1 and +1), **not** “predicted stars.”

If fusion still decides “who is best” using **the same error formula** as for stars, comparing CB to true ratings is like **comparing apples to oranges**.  
The “winner” label for each user can be **wrong or noisy**, so the model that picks weights learns **muddled rules**.

**Simple analogy:** Judging a cook, a DJ, and a painter with **only** “how close their number is to 7” — when the DJ’s score was never meant to be “out of 10” in the same way.

---

### 3. We squash each expert’s scores before mixing — that can hide real strength

Before mixing, each expert’s long list of scores is **rescaled** so the smallest becomes 0 and the largest becomes 1 **for that user**.

**Why that can hurt:**

- A **strong** CF signal and a **weak or random** signal can both get stretched to fill 0–1.
- Then we **add** them with weights. A noisy signal can **wash out** the careful ordering CF had built.

**Simple analogy:** You have one very clear ranking of movies, and three fuzzy lists. If you first **erase the real gaps** between good and bad on every list, then blend, the clear list no longer dominates the way it should.

---

### 4. Trending is not really “taught” the same way in fusion training

In training, **trending** is not compared fairly to stars the way CF is. The code uses a **stand‑in** (copy of CF’s error) so trending never gets a **clean, honest** “best expert” label.

At **test** time, trending can still get **non‑zero weight** and change the list — so we sometimes **add** trending **without** having trained the fusion to know **when** trending actually helps.

**Simple analogy:** Hiring a fourth advisor who never went through the same interview, but still gets a vote in the final decision.

---

### 5. Fusion picks roughly “one best expert” per user — real life wants a blend

The meta model is built around picking a **single best** type of expert per user, then spreading weight with softmax.

In practice, the **best** setup is often **a mix** (your runs showed a **fixed half CF, half CB** blend did very well).  
A system that pushes toward **one winner** can miss that **sweet blend**.

**Simple analogy:** Dinner is best as “half rice, half curry” — not “only rice” or “only curry” chosen by a coin flip every night.

---

## Part 2 — Trending agent (can still make things worse)

### 1. It measures “buzz,” not “you will love it”

Trending answers: **“Is this movie getting unusually many ratings lately?”**  
It does **not** directly answer: **“Will you give it 4 or 5 stars?”**

If fusion gives trending **too much** say, the top 10 can fill with **popular right now** instead of **best for you**.

---

### 2. Genre filter can turn many scores to zero

Movies that do not match your **genre profile** enough get trending score **zeroed**.  
That can make trending **sparse** or **patchy**. After rescaling and mixing, that can behave in **surprising** ways next to smooth CF scores.

---

### 3. It is mixed with rating-like scores after normalization

So a **small** trending number and a **large** CF rating can look more “equal” after per‑user min–max than they should — another way the **wrong** movies can float up.

---

## What to remember for your research

1. **Fusion is the usual culprit** when “Full AMARS” loses to CF or to **CF + CB fixed blend** — not because “combining is bad,” but because **how** we combine and **what** we optimize do not line up with **ranking quality**, and **CB vs star scale** is easy to get wrong.

2. **Trending** can add noise if it gets weight **without** being trained on a goal that matches **your** evaluation.

3. **Fixing** this in a paper or project usually means: align scales (especially CB), align training with **top‑K** or ranking, simplify normalization, and/or cap how much non‑rating signals can move the list.

---

## Fixes you can use in this repo (already wired in `config.py`)

These defaults aim to stop the worst failures without rewriting the whole system:

| Setting | What it does |
|--------|----------------|
| `FUSION_CB_SCALE_TO_RATINGS` | Before comparing CB to star ratings on validation, CB cosine scores are stretched to the **[1, 5]** range **for that user’s val items only**, so MSE is not meaningless. |
| `FUSION_TRAIN_THREE_CLASSES` | The meta-learner is trained on **three** choices only: CF, CB, Temporal. **Trending is not** given a fake “same error as CF” label. |
| `FUSION_TRENDING_PRIOR` | After the 3-way softmax, a **fixed small slice** of weight (e.g. 8%) goes to trending so it can nudge the list but not hijack training. |
| `FUSION_MAX_TRENDING_WEIGHT` | **Hard cap** on trending so buzz cannot dominate. |
| `FUSION_MIN_CF_WEIGHT` / `FUSION_MIN_CB_WEIGHT` | **Floors** so fusion rarely zeros out the strong baselines. |

**Tuning tips:** If results are still weak, lower `FUSION_TRENDING_PRIOR` and `FUSION_MAX_TRENDING_WEIGHT`, or raise the CF/CB floors slightly. For research, the next big step is still **training fusion toward ranking** (e.g. val NDCG), which needs more code.

**Legacy behaviour:** Set `FUSION_TRAIN_THREE_CLASSES = False` and `FUSION_CB_SCALE_TO_RATINGS = False` in `config.py` to get the old 4-class + raw CB MSE behaviour (not recommended).

---

## Related files in this project

| Topic        | File                      |
|-------------|---------------------------|
| How fusion mixes | `agents/fusion_agent.py` |
| How trending scores | `agents/trending_agent.py` |
| CB scores (similarity) | `agents/cb_agent.py` |
| Full pipeline | `main.py` |
| Agent overview | `README.md` |

---

*This document is a plain-language companion to technical debugging. The project now includes optional **fusion fixes** in `config.py` / `agents/fusion_agent.py`; for strongest research claims you may still want ranking-based fusion training.*
