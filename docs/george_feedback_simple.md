# George's Feedback on AMARS — Simple Explanation

George reviewed the AMARS paper and raised **two main points**. This file explains both in plain language, with an example, and what he suggested doing about each.

---

## Quick reminder: what the Fusion Gate does

AMARS has several recommenders:

- **CF** — "people similar to you liked this"
- **CB** — "this is similar to things you liked before"
- **Temporal** — "this matches what you liked recently"
- **Trending** — "this is popular right now"

The **Fusion Gate** decides, for each user, how much to trust each one. For example: 45% CF, 25% CB, 28% Temporal, 2% Trending.

---

## Point 1: The gate is trained for the wrong test

### What George said

The gate learns to pick the recommender that **guesses star ratings best**, but the paper judges the system on **how good the top 10 list is** (NDCG@10). These are two different skills. A recommender can guess stars well but still build a poor top 10 list.

### Example

A user, **Ali**, rated 10 movies during the validation period. Each recommender guesses his star ratings:

| Movie | Ali's real rating | CF guess | CB guess |
|---|---|---|---|
| Inception | 4 | 3.8 | 3.1 |
| Titanic | 2 | 2.3 | 3.0 |

CF's guesses are closer, so Ali is labelled a **"CF user"** and the gate mostly trusts CF for him.

But the real test is different: out of 15,000 movies, does Ali's **top 10 list** contain movies he later liked?

| | CF's top 10 | CB's top 10 |
|---|---|---|
| Movies Ali later liked | 1 | 4 |

CB is much better at the real test, but it lost the star-guessing test, so the gate never learned to trust it.

**Simple analogy:** it's like training a student for a spelling test and then grading them on essay writing.

### What George suggested

**Train the gate directly on ranking, not on star-guessing labels.**

How it works (this method is called **BPR**):

1. Take a movie Ali **liked** (e.g. *Interstellar*).
2. Take a **random** movie he never watched (e.g. *Paw Patrol: The Movie*).
3. Blend the recommenders' scores using the gate's current weights.
4. Check: does *Interstellar* score higher than *Paw Patrol*?
   - **Yes** → good.
   - **No** → shift the weights toward the recommender that ranked *Interstellar* higher.
5. Repeat for thousands of liked/random pairs across all users.

The gate then learns the mix that **puts liked movies above unliked ones** — exactly what a good top 10 list needs.

**In one line:** stop teaching the gate to guess stars; teach it to rank liked movies higher.

---

## Point 2: The comparison doesn't test the gate fairly

### What George said

The paper compares two systems that differ in **two ways at once**, so you can't tell whether the gate itself helps. Mentioning this in Section 5.2 is not enough — the experiment needs to actually be done.

### Example

Current comparison:

| System | Recommenders used | How weights are chosen |
|---|---|---|
| Full AMARS | CF + CB + Temporal + Trending | **Learned** per user by the gate |
| Fixed blend | CF + CB only | **Fixed**, same for everyone |

The fixed blend scores slightly higher (0.0448 vs 0.0438). But why?

- Maybe the gate is worse than fixed weights, **or**
- Maybe adding Temporal and Trending hurts.

Two things changed, so there's no way to know.

**Simple analogy:** comparing two cakes that use a different recipe **and** a different oven, then trying to blame the oven.

### What George suggested

**Run a fair comparison where only the gate changes.**

Keep **all four** recommenders exactly as in Full AMARS, and replace only the learned weights with **fixed weights that are the same for every user**:

| System | Recommenders used | How weights are chosen |
|---|---|---|
| Full AMARS | CF + CB + Temporal + Trending | Learned per user |
| **New: Fixed 4-signal blend** | CF + CB + Temporal + Trending | Fixed, same for everyone |

Two easy ways to choose those fixed weights:

1. **Average weights** — use the average of the weights AMARS gives across all users.
2. **Tuned weights** — try different fixed combinations on the validation data and keep the best.

### How to read the result

- **AMARS wins** → giving each user their own mix really helps.
- **Fixed blend wins or ties** → the gate adds nothing beyond a good fixed mix. The negative result is now *proven*, not just assumed.

---

## Summary

| | George's point | What to do |
|---|---|---|
| **1** | The gate learns from star-guessing, but is judged on ranking | Train the gate on ranking — implemented as **BPR** ([`george_bpr_gate.md`](george_bpr_gate.md)) and as **NDCG@K labels** ([`george_ndcg_gate.md`](george_ndcg_gate.md)); George asked for the idea, not a named algorithm |
| **2** | The comparison changes two things at once | Add fixed-weight same-signal baselines — [`george_point2.md`](george_point2.md) (`AMARS_GEORGE_P2=1`) |

Doing both makes the paper stronger whatever the results show: either the gate wins once it's trained and tested properly, or the paper clearly proves it doesn't.

**Note:** The BPR steps above are one common recipe for Point 1. NDCG@K labels are closer to the paper’s exam metric; see [`george_ndcg_gate.md`](george_ndcg_gate.md) for Amazon numbers and how to run.
