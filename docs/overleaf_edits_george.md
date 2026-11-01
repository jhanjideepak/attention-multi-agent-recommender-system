# Overleaf edits — George's feedback results

How to use this file: for each edit, press **Ctrl/Cmd+F** in Overleaf and search for the **Find** text.
Then replace it, or insert after it, with the LaTeX block given. The line numbers refer to
`AMARS_arXiv_twocol_v3 (2).tex` and are approximate, because they shift as you edit.

Edits are listed from top to bottom of the paper. **Must** = required for correctness.
**Should** = strongly recommended.

| # | Where | What | Priority |
|---|---|---|---|
| 1 | Abstract | Add the controlled-experiment result; describe signals correctly | Must |
| 2 | Introduction | Same, plus updated contribution 2 | Must |
| 3 | 3.2.4 Trending | Trending is not blended in the default mode | Must |
| 4 | 3.3 Fusion | Describe the constraints exactly as the code applies them | Must |
| 5 | 3.4 Explanation | % in explanations are gate weights, not blend weights | Must |
| 6 | 4.3 Baselines | Add baselines (e) and (f) and the two gate variants | Must |
| 7 | **New 5.2** | New subsection + new table with all of George's results | Must |
| 8 | 5.3 Ablation | Relabel two rows; replace the "would be needed" sentence | Must |
| 9 | 5.5 User history | Note that the weights are gate weights before the cap | Should |
| 10 | 5.6 Explanations | Add effective-weight caveat | Should |
| 11 | 5.7 Summary | Update | Must |
| 12 | 6.2 Discussion | Rewrite with evidence instead of guesses | Must |
| 13 | Limitations | Update the objective-mismatch sentence | Must |
| 14 | Future Work | Ranking-aware training has now been tried | Should |
| 15 | Conclusion | "superior" → "inferior"; update the reasons | Must |

All the numbers below come from `outputs/george_p2/`, `outputs/george_ndcg/`, `outputs/george_bpr/`
and the matching Amazon folders.

---

## 1. Abstract (line ~55–57)

**Find:**
```
combines CF, CB, temporal, and trending scores through a multinomial logistic regression gate
```
**Replace with:**
```
combines CF, CB, and temporal scores through a multinomial logistic regression gate
```

**Find:**
```
Thus, learned gating does not improve aggregate ranking accuracy over a well-tuned fixed blend. It also remains below the neural baselines NCF, LightFM, and MultVAE.
```
**Replace with:**
```
Thus, learned gating does not improve aggregate ranking accuracy over a well-tuned fixed blend. Controlled experiments show why: assigning every user the gate's average weights gives the same accuracy as the learned user-specific weights ($0.0436$ vs.\ $0.0438$), and training the gate on ranking-based labels or with a pairwise ranking loss does not close the gap. The deficit is therefore explained by a less favourable average mixture rather than by user-specific variation. AMARS also remains below the neural baselines NCF, LightFM, and MultVAE.
```

**Find:**
```
the learned weights exhibit interpretable relationships with user history: the CF weight increases
```
**Replace with:**
```
the learned weights exhibit interpretable relationships with user history: the gate's CF weight increases
```

---

## 2. Introduction (line ~122–141)

**Find:**
```
We present AMARS, a hybrid recommendation architecture that combines Collaborative Filtering, Content-Based, Temporal, and Trending signals using a learned user-specific gating mechanism.
```
**Replace with:**
```
We present AMARS, a hybrid recommendation architecture that combines Collaborative Filtering, Content-Based, and Temporal signals using a learned user-specific gating mechanism; a Trending component is also implemented but is excluded from the default score blend.
```

**Find:**
```
However, the CB weight remains close to its imposed minimum, limiting the extent of the learned adaptation.
```
**Replace with:**
```
However, the CB weight remains close to its imposed minimum, limiting the extent of the learned adaptation. Controlled experiments that keep the same signals but fix the weights for all users, and that retrain the gate with ranking-based objectives, show that the user-specific component of the weights does not change ranking accuracy.
```

**Find (contribution 2):**
```
    \item An analysis of the negative aggregate-accuracy result, showing that learned gating does not outperform a validation-tuned fixed blend and identifying limitations of the current formulation.
```
**Replace with:**
```
    \item A controlled analysis of the negative aggregate-accuracy result. Holding the recommendation signals fixed, we show that replacing the learned user-specific weights with their mean leaves accuracy unchanged, and that training the gate with NDCG-based labels or a BPR ranking loss does not outperform a validation-tuned fixed blend.
```

---

## 3. Method → Trending Recommendation (line ~448–453)

**Find:**
```
Instead, a fixed $2\%$ prior is allocated to Trending at
inference, subject to a maximum contribution of $5\%$. This allows recent
popularity to influence the final ranking without requiring it to
participate in the rating-based meta-learning objective.
```
**Replace with:**
```
Instead, a fixed $2\%$ prior is allocated to Trending in the gate output,
subject to a maximum of $5\%$. In the default scoring configuration used for
all reported results, this Trending weight is redistributed equally to CF
and CB and trending scores are not added to the final score; Trending
therefore serves only as an optional explanation signal. The effect of
blending trending scores is examined in the ablation study
(Section~\ref{sec:ablation}).
```

---

## 4. Method → User-Specific Fusion, constraints (line ~514–532)

**Find:**
```
The resulting weights are subsequently adjusted using fixed constraints. A
$2\%$ prior is reserved for Trending, CF and CB are each constrained to have
a minimum contribution of $25\%$, Trending is capped at $5\%$, and the
Temporal contribution is capped at $10\%$. Any weight removed by these
constraints is redistributed between CF and CB, after which the four
component weights are renormalised to sum to one. These constraints ensure
that no component is completely removed from the final recommendation.
```
**Replace with:**
```
The resulting weights are subsequently adjusted in two stages. In the gate
output, $2\%$ of the mass is reserved for Trending (capped at $5\%$), and
CF and CB are raised to at least $0.25$ before the weights are renormalised;
because renormalisation follows the floors, the realised minimum is slightly
below $0.25$ (e.g.\ mean CB weight $0.24$). We refer to these values as
\emph{gate weights}. When scoring items, the Trending weight is redistributed
equally to CF and CB, and the Temporal weight is capped at $0.10$ with the
excess also split equally between CF and CB. We refer to the result as the
\emph{blend weights} $w_k(u)$; these are the weights that determine the
ranking. On MovieLens the mean blend weights are approximately
CF\,=\,0.55, CB\,=\,0.35, and Temporal\,=\,0.10.
```

**Then find (end of the fusion subsection):**
```
component $k$ and $w_k(u)$ is its final user-specific weight. Items already
observed by the user are excluded from the final ranking.
```
**Insert directly after it:**
```

\paragraph{Ranking-aware gate variants.}
To test whether the MSE-based labels limit the gate, we train it in two
additional ways while keeping the components, features, and scoring rules
unchanged. The \emph{NDCG-label gate} retains the logistic regression but
labels each user with the component whose stand-alone top-10 list achieves
the highest validation NDCG@10, excluding training items; when all three
components score zero or tie, the MSE label is retained. The \emph{BPR gate}
replaces the classifier with a linear layer over the same standardised
features followed by the same temperature-scaled softmax, and is trained
with the Bayesian personalised ranking loss \citep{rendle2009bpr} on ten
pairs per user, each consisting of a liked validation item (rating
$\geq 4.0$) and a uniformly sampled item the user has not rated. In both
variants the component models remain frozen and the same constraints are
applied at inference.
```

---

## 5. Method → Explanation Generation (line ~552–556)

**Find:**
```
The reported contribution percentage is taken directly from the final
fusion weight.
```
**Replace with:**
```
The reported contribution percentage is taken from the gate weight of the
dominant component, i.e.\ before the Temporal cap and Trending
redistribution described in Section~\ref{sec:fusion}.
```

**Find:**
```
This provides a direct correspondence between
the reported explanation and the underlying fusion weights.
```
**Replace with:**
```
This identifies the dominant component correctly, but the reported
percentage can differ from that component's share of the final score
(Section~\ref{sec:explanations}).
```

---

## 6. Experimental Setup → Baselines (line ~627)

**Find:**
```
MovieLens and $0.05$ for Amazon Video Games. These dataset-specific weights
are fixed for all users at test time.
```
**Insert directly after it (new paragraph):**
```

Because these fixed blends use only CF and CB, whereas AMARS also uses the
Temporal signal, a comparison with them changes both the signals and the
way they are weighted. We therefore add two fixed baselines that use exactly
the same signals and scoring rules as Full AMARS and differ only in that
the weights are identical for all users. Baseline \textbf{(e)} assigns every
user the mean AMARS blend weights (computed over a random sample of 20,000
training users on MovieLens and over all users on Amazon). Baseline
\textbf{(f)} selects fixed weights on the validation set by searching
$w_{\mathrm{Temp}}\in\{0,0.05,0.10\}$ and
$w_{\mathrm{CF}}\in\{0,0.05,\ldots,1-w_{\mathrm{Temp}}\}$, with
$w_{\mathrm{CB}}=1-w_{\mathrm{CF}}-w_{\mathrm{Temp}}$. We also report the
NDCG-label and BPR gate variants described in Section~\ref{sec:fusion}.
```

> Check: `amazon_eval/run_amars.py` probably averages over all Amazon users, but confirm this. If it uses a sample, change the wording.

---

## 7. NEW subsection in Results: Controlled Gating Experiments

**Find (end of 5.1, just before the Ablation subsection):**
```
retaining a transparent relationship between those weights and the underlying
recommendation signals.

\subsection{Ablation Analysis}
```
**Paste the following between `...recommendation signals.` and `\subsection{Ablation Analysis}`:**
```

\subsection{Controlled Gating Experiments}
\label{sec:controlled}

The comparison above leaves two questions open. First, the fixed
CF+CB baselines differ from AMARS in both the signals used and the way they
are weighted. Second, the gate is trained to predict the component with the
lowest validation MSE, whereas the system is evaluated with NDCG@10.
Table~\ref{tab:controlled} addresses both. All rows use the same frozen
components and scoring rules as Full AMARS; only the way the weights are
obtained changes.

\begin{table*}[t]
\centering
\caption{Controlled gating experiments (NDCG@10 with 95\% bootstrap CI).
All systems use the same CF, CB, and Temporal components and the same
scoring rules as Full AMARS. Fixed weights are given as CF/CB/Temporal.}
\label{tab:controlled}
\small
\begin{tabular}{lcc}
\toprule
System & MovieLens 20M & Amazon Video Games \\
\midrule
\multicolumn{3}{l}{\emph{Learned user-specific weights}} \\
AMARS, MSE-label gate (default)
& 0.0438 {\scriptsize[.0432,.0444]}
& 0.0064 {\scriptsize[.0057,.0070]} \\
AMARS, NDCG-label gate
& 0.0437 {\scriptsize[.0431,.0443]}
& 0.0058 {\scriptsize[.0052,.0064]} \\
AMARS, BPR gate
& 0.0291 {\scriptsize[.0285,.0295]}
& 0.0095 {\scriptsize[.0086,.0103]} \\
\midrule
\multicolumn{3}{l}{\emph{Fixed weights, identical for all users}} \\
(e) Mean AMARS weights
& 0.0436 {\scriptsize[.0430,.0442]}
& 0.0064 {\scriptsize[.0057,.0071]} \\
\quad weights
& {\scriptsize .55/.35/.10}
& {\scriptsize .50/.40/.10} \\
(f) Validation-tuned
& 0.0456 {\scriptsize[.0450,.0462]}
& 0.0096 {\scriptsize[.0088,.0105]} \\
\quad weights
& {\scriptsize .60/.40/.00}
& {\scriptsize .00/.95/.05} \\
\bottomrule
\end{tabular}
\end{table*}

\textbf{Isolating user-specific weighting.}
Baseline (e) differs from Full AMARS only in that every user receives the
same, average weights. The two obtain practically identical NDCG@10 on both
datasets (0.0438 vs.\ 0.0436 on MovieLens; 0.0064 vs.\ 0.0064 on Amazon),
with overlapping confidence intervals. The per-user variation in the learned
weights therefore does not produce a measurable change in ranking accuracy.
Baseline (f), tuned over the same signals, reaches 0.0456 on MovieLens and
0.0096 on Amazon, matching the CF+CB validation-tuned blend; the search
assigns Temporal a weight of 0.00 on MovieLens and 0.05 on Amazon. The gap
between AMARS and the best fixed blend is thus explained by the gate's
average mixture being less favourable than the tuned mixture, rather than by
the user-specific component of the weights.

\textbf{Ranking-aware training.}
The NDCG-label gate performs the same as the MSE gate on MovieLens (0.0437)
and slightly worse on Amazon (0.0058). Only about 14\% of MovieLens users
and 2\% of Amazon users obtain a unique NDCG winner; for the rest, no single
component retrieves a liked validation item in its top 10, or two components
tie, so the MSE label is retained and the learned weights change little. The
BPR gate collapses to an almost identical mixture for all users, with
near-zero feature coefficients and nearly all raw weight on CB (CF 0.20 and
CB 0.78 after the floors). This global mixture is close to the best fixed
blend on Amazon (0.0095), where CB is the strongest signal, but
substantially worse on MovieLens (0.0291). Uniformly sampled negatives are
mostly unpopular items that CB separates easily from liked items, whereas a
top-10 list must rank liked items above popular unseen items, where CF is
more informative.

Taken together, neither removing the user-specific variation nor changing
the gate's training objective alters the main result: in this setting, a
single validation-tuned blend of the same signals is at least as accurate
as learned user-specific gating.
```

---

## 8. Ablation (line ~858–899)

**Table 3 rows. Find:**
```
Remove Temporal & 0.0415 & $-$0.0023 \\
Remove Trending & 0.0395 & $-$0.0043 \\
```
**Replace with:**
```
No Temporal; Trending blended at 2\% & 0.0415 & $-$0.0023 \\
Temporal uncapped ($\approx$30\%) & 0.0395 & $-$0.0043 \\
```

**Optional (Remove CF/CB rows):** these rows equal the CB-only and CF-only runs. Either rename them
`CB only (= remove CF)` and `CF only (= remove CB)`, or add this footnote under the table:
```
\par\smallskip
\parbox{\columnwidth}{\footnotesize Remove CF and Remove CB correspond to the
CB-only and CF-only systems. Full AMARS does not blend trending scores
(Section~\ref{sec:fusion}).}
```

**Find:**
```
results in smaller decreases.
```
(the first paragraph of 5.3)
**Replace with:**
```
results in smaller decreases. Because the default configuration caps the
Temporal weight at 0.10 and does not blend trending scores, the last two
rows are better read as follows: replacing Temporal with a 2\% Trending
component lowers NDCG@10 to 0.0415, and removing the Temporal cap (raising
its weight to roughly 0.30) lowers it to 0.0395.
```

**Find:**
```
results in smaller reductions to 0.0415 and 0.0395, respectively, suggesting
that these signals provide additional but more limited contributions.
```
**Replace with:**
```
results in smaller reductions to 0.0415 and 0.0395 under the configurations
described above, suggesting that a small, capped Temporal weight is useful
while a large one is harmful.
```

**Find:**
```
additional contributions. A direct comparison that retains all four signals
while replacing the learned gate with fixed weights would be needed to
isolate the effect of the gating mechanism itself.
```
**Replace with:**
```
additional contributions. The effect of the gating mechanism itself is
isolated in Section~\ref{sec:controlled}, where all signals are retained and
only the learned weights are replaced by fixed ones.
```

---

## 9. User-History Analysis (line ~994 and ~1021)

**Find (Table 5 caption):**
```
\caption{NDCG@10 and mean Fusion weights by user-history length on MovieLens
20M.}
```
**Replace with:**
```
\caption{NDCG@10 and mean gate weights by user-history length on MovieLens
20M. Weights are gate outputs before the Temporal cap; in the final score
the Temporal weight is capped at 0.10 and the excess is split between CF and
CB.}
```

**Find (Figure 4 caption):**
```
average CF weight increases with history length, while the CB weight remains
close to its lower bound.}
```
**Replace with:**
```
average CF weight increases with history length, while the CB weight remains
close to its lower bound. Weights are gate outputs before the Temporal cap;
the y-axis label ``attention weight'' refers to these gate weights.}
```

**Find:**
```
available.

However, AMARS remains slightly below the fixed 0.5/0.5 hybrid in each
```
**Replace with:**
```
available. After the Temporal cap, the corresponding CF blend weights are
approximately 0.52, 0.54, and 0.58, so the realised variation across
segments is small.

However, AMARS remains slightly below the fixed 0.5/0.5 hybrid in each
```

---

## 10. Explanation Analysis (line ~1093–1099)

**Find:**
```
These examples demonstrate a direct correspondence between the explanation
template and the underlying fusion mechanism.
```
**Replace with:**
```
These examples show that the explanation identifies the dominant component
correctly. However, the reported percentages are gate weights. After the
Temporal cap and Trending redistribution, the CF blend weights for these
users are approximately 0.57, 0.55, and 0.57, rather than 0.48, 0.43, and
0.47. A faithful percentage should therefore be computed from the blend
weights.
```

> Optional code fix instead: make `explanation_agent.py` use the effective weights
> (`effective_blend_weights()` in `evaluation/george_point2.py`). Then only the three
> numbers above need regenerating.

---

## 11. Summary of Findings (line ~1112–1116)

**Find:**
```
baselines. The ablation results indicate that the CF+CB combination accounts
for most of the ranking performance, with Temporal and Trending providing
smaller additional contributions.
```
**Replace with:**
```
baselines. The ablation results indicate that the CF+CB combination accounts
for most of the ranking performance. Controlled experiments show that
replacing the learned weights with their average leaves accuracy unchanged,
and that ranking-aware training of the gate (NDCG-based labels or a BPR
loss) does not outperform a validation-tuned fixed blend.
```

---

## 12. Discussion 6.2: rewrite (line ~1148–1170)

**Replace the whole subsection** (from `\subsection{Why Does the Learned Gate Trail Fixed Blending?}`
up to, but not including, `\subsection{Cross-Dataset Behaviour and Limitations}`) with:
```
\subsection{Why Does the Learned Gate Trail Fixed Blending?}

The controlled experiments in Section~\ref{sec:controlled} separate two
possible explanations. If user-specific weighting were harmful, assigning
every user the gate's average weights should improve accuracy; instead,
baseline (e) and Full AMARS are practically identical on both datasets. The
deficit therefore comes from the average mixture: the gate's mean blend
(CF\,=\,0.55, CB\,=\,0.35, Temporal\,=\,0.10 on MovieLens) is less
favourable than the validation-tuned mixture (0.60/0.40/0.00).

Two factors explain why the learned weights vary little. First, the
constraints compress the weight space: the CB weight stays near its floor,
and the Temporal cap removes most of the Temporal variation the gate
produces, so the realised CF blend weight moves only from about 0.52 to
0.58 across history segments. Second, the user-context features carry
little information about which mixture ranks best for a given user. Two of
the seven features are constant or duplicated, and when the gate is trained
directly with a ranking loss its feature coefficients shrink to near zero
and it converges to a single global mixture.

The objective mismatch between MSE-based labels and NDCG evaluation is real,
but correcting it did not help in our experiments. NDCG-based labels are
informative for only a minority of users, because single components rarely
retrieve a liked validation item in their top 10, and BPR with uniformly
sampled negatives favours CB because random items are easy to separate from
liked items. A ranking objective with harder, popularity-aware negatives, or
direct optimisation of validation NDCG over the blend weights, would be a
more appropriate test of ranking-aware gating.
```

---

## 13. Limitations (line ~1197)

**Find:**
```
Third, the Fusion Gate is trained using a discrete label corresponding to the component with the lowest validation MSE, while the final system produces continuous fusion weights and is evaluated using NDCG@10, creating an objective mismatch that may limit the effectiveness of the learned weights.
```
**Replace with:**
```
Third, the default Fusion Gate is trained using a discrete label corresponding to the component with the lowest validation MSE, while the final system is evaluated using NDCG@10. Training the gate with NDCG-based labels or a BPR loss did not improve accuracy, but our BPR variant uses uniformly sampled negatives, and stronger ranking objectives were not explored.
```

**Find:**
```
The 25\% minimum weights for CF and CB also constrain the degree of user-specific adaptation.
```
**Replace with:**
```
The 25\% minimum weights for CF and CB and the 10\% Temporal cap also constrain the degree of user-specific adaptation, and the Trending component is not blended into the default score.
```

---

## 14. Future Work (line ~1205)

**Find:**
```
Second, the Fusion Gate could be trained
with a ranking-aware objective or continuous targets reflecting the relative
performance of multiple components, addressing the mismatch between its
training objective and NDCG-based evaluation.
```
**Replace with:**
```
Second, although NDCG-based labels and a BPR loss with uniform negatives
did not improve the gate, ranking objectives with popularity-aware or hard
negatives, or direct optimisation of validation NDCG over the blend weights,
remain to be tested, together with user features that vary more informatively
across users.
```

---

## 15. Conclusion (line ~1232–1236)

**Find:**
```
This highlights a limitation of the current gating formulation rather than
evidence that user-specific fusion is inherently superior to fixed blending.
The objective mismatch between component selection and ranking evaluation,
the linear gating model, and the constrained weight space provide concrete
directions for improving the approach.
```
**Replace with:**
```
Controlled experiments show that replacing the learned user-specific weights
with their average leaves accuracy unchanged, and that ranking-aware training
of the gate does not close the gap to a validation-tuned blend. This
highlights a limitation of the current gating formulation rather than
evidence that user-specific fusion is inherently inferior to fixed blending.
The constrained weight space, the weakly informative user features, and the
choice of ranking objective provide concrete directions for improving the
approach.
```

**Find:**
```
of obtaining accuracy gains from interpretable gating. Future work will
explore ranking-aware training, stronger recommendation components, more
```
**Replace with:**
```
of obtaining accuracy gains from interpretable gating. Future work will
explore stronger ranking objectives, stronger recommendation components, more
```

---

## Before you compile: checklist

- [ ] The new table uses `\multicolumn`. `multirow` is already loaded and `\multicolumn` is built in, so nothing new is needed.
- [ ] `\citep{rendle2009bpr}` is already in your reference list.
- [ ] New labels `sec:controlled` and `tab:controlled`. Compile twice so the references resolve.
- [ ] The Abstract no longer says "trending" in the gate sentence; check that the rest of the abstract agrees.
- [ ] Confirm the Amazon (e) averaging (all users or a sample) in `amazon_eval/run_amars.py` (see edit 6).
- [ ] Optional: a paired significance test of AMARS vs (e). The text above only says "practically identical
      with overlapping CIs", which is safe without a test.
