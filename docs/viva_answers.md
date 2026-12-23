# Viva answers — Day 14 (NLP foundations & text classification)

Written to be answerable without notes. Numbers refer to `reports/metrics.json`
(corpus SHA-256 `b7d0a947…8b793`, seeds: dataset 7, split 42, CV 42).

---

## 1. Why can aggressive text normalization hurt?

Normalization is only safe when it removes *variation that carries no signal*. Aggressive
normalization removes variation that *does* carry signal, and the damage is invisible until you
measure it.

Concrete failure modes, with this project as the example:

| normalization | what is lost | effect here |
|---|---|---|
| masking all digits (`500` → `<num>`) | error codes, amounts, order ids | "error 500" and "charged 40" collapse to the same feature; `error 500` is one of the strongest technical signals in the corpus |
| deleting URLs / e-mails instead of replacing them | the *fact* that a link existed | "the reset link in the e-mail has expired" loses its account signal |
| removing stop words | negation and scope | "the refund was **not** applied" → "refund applied"; the model can no longer tell the complaint from its resolution |
| stemming | derivational meaning | `billing → bill` is harmless, `pricing → pric` and `shipping → ship` (a verb) are not; the top-feature table becomes unreadable |
| lowercasing everything | acronyms, product codes | `API`, `CSV`, `ACC-2231` are informative tokens in real tickets |

Measured on this corpus (5-fold out-of-fold macro-F1, identical model):

| preprocessing | OOF macro-F1 | vocabulary |
|---|---:|---:|
| raw | **1.000** | 419 |
| stop words + lemmatization | 0.993 | 361 (−14 %) |
| stop words + stemming | 0.988 | 346 (−17 %) |

The lesson is not "never normalize", it is **measure the normalization as part of the model**.
The trade-off is real: the aggressive variants are smaller and faster and would probably win on
a corpus with heavy morphological variation, which is why the comparison is a flag
(`build_variants()`) rather than a comment.

---

## 2. What does TF-IDF emphasize?

TF-IDF is a product of two opposing counts.

* **TF** (`term frequency`) — how much a term matters *inside this document*. With
  `sublinear_tf=True` the implementation uses `tf = 1 + ln(count)`, so the tenth repetition of
  "invoice" counts barely more than the second. Without it, one repeated word dominates the row.
* **IDF** (`inverse document frequency`) — how much a term matters *across the corpus*:
  `idf(t) = ln((1 + n) / (1 + df(t))) + 1` (smoothed, `n` = training documents, `df` = documents
  containing `t`). A term in every document gets `idf ≈ 1`; a term in one document of 212 gets
  `idf ≈ ln(213/2) + 1 ≈ 5.7`.

The product emphasizes **terms that are frequent in a document but rare in the collection** —
i.e. the queue-specific vocabulary. In this corpus that is exactly what shows up in
`reports/top_features.md`: `email`, `verification`, `linked` (account), `dollar`, `cancelled`,
`subscription` (billing), `tracking`, `received`, `courier` (delivery), `upload`, `500`,
`dashboard` (technical). Boilerplate that appears in every ticket (`please`, `thanks`, `asap`,
`team`) is pushed towards zero, and rows are L2 normalized so a long ticket and a short ticket
are compared on direction, not length.

Note what IDF is *not*: it is not a measure of importance for a specific class. A word rare in
the corpus but irrelevant to the label also gets a high IDF; that is why the per-class view
(`feature_log_prob_` centred by class mean) is used for interpretation, and why TF-IDF alone is
not a feature-selection method.

---

## 3. Why use a pipeline for vectorization and classification?

Because the vectorizer **learns** state, and learned state must be fitted inside the training
split. A pipeline makes that a structural guarantee instead of a discipline.

What is fitted:

| step | state learned from data |
|---|---|
| preprocessing | nothing (stateless functions) |
| vectorizer | vocabulary, document frequencies, IDF weights |
| classifier | class priors, feature log-probabilities |

The failure mode without a pipeline is subtle and very common: fit the vectorizer on the full
dataset (because "vectorizing is preprocessing"), then split, then train. The vocabulary and the
IDF weights have then already seen the test documents. Nothing crashes, the code looks fine, and
the score is optimistic — by a lot when duplicates or near-duplicates exist, which is exactly
this corpus (5 duplicate groups in the raw file).

What the pipeline buys, concretely:

1. `Pipeline.fit` fits step *i* on the output of step *i−1*, always on training rows; the
   evaluation rows only ever go through `transform`.
2. Cross-validation becomes honest: each fold gets a **fresh** vectorizer
   (`out_of_fold_predictions` takes a factory, not an estimator).
3. Hyper-parameters can be reached by name (`clf__alpha`, `vectorizer__ngram_range`), so the
   whole preprocessing + model configuration is one object to serialize and one object to
   reproduce.
4. The guarantee is testable: `tests/test_pipeline.py::TestNoLeakage` asserts that `idf_` equals
   a manual computation over the training rows **and differs** from the IDF of train+test, that
   test-only terms are absent from the vocabulary, and that `predict` never mutates the fitted
   vectorizer.

---

## 4. How does label noise affect evaluation?

Label noise puts a **ceiling** below 1.0, biases **per-class** numbers, and makes error analysis
ambiguous. Three distinct effects, all present in this project's raw data:

**(a) Irreducible error (ceiling).** Two rows with the same normalized text and different labels
exist in the raw file (`conflicting_groups: 2`). At least one of them is wrong no matter what
the model does, so the achievable accuracy is below 1.0 by construction. With 2 conflicting
pairs in 299 rows the effect is ~0.7 points — small here, but it is why a "0.98" claim needs the
noise estimate next to it.

**(b) Duplicates inflate the score.** The raw file has 5 duplicate groups (3 exact, 2 that differ
only in case/spacing/punctuation). If duplicates straddle the split, the model is tested on text
it memorized, and the score goes *up*. That is the dangerous direction: noise that makes the
model look better. Detection is normalization-aware (`audit_tickets` compares token sequences,
not raw strings), and the cleaning step keeps one copy.

**(c) Noise masquerades as model error.** In error analysis, a misclassified ticket is either
"the model is wrong" or "the label is wrong". Without inspecting the text, both look identical
in the metric. The practical protocol used here: read every error, classify it as
ambiguity / multi-intent / vocabulary gap / label noise, and only then decide whether to change
the model. In §7.3 of the README all four errors turn out to be ambiguity or multi-intent —
none is a feature bug.

**Why this project's decisions follow from it:** conflicting pairs are dropped (keeping one copy
would bake a coin flip into training), duplicates are removed *before* splitting (so they cannot
leak), the cleaned corpus is re-audited to prove the defects are gone, and a hand-written
ambiguous stress set is reported separately (0.833) instead of being mixed into the headline
number. If the noise were estimated rather than removed, the honest reporting format is
`accuracy = 0.986 ± label-noise ceiling`, never `accuracy = 0.986` alone.

---

## Bonus — questions that follow naturally

**Why macro-F1 rather than accuracy?** Classes are 42/31/16/11 %. "Always billing" scores 0.42
accuracy but 0.149 macro-F1 — accuracy hides a dead classifier, macro-F1 does not. Weighted-F1 is
reported next to it so the reader can see how much of the score comes from the majority queue,
and every per-class row carries its `support`.

**Why report out-of-fold numbers when you already have a hold-out?** A 71-ticket hold-out moves
by 1.4 points per single ticket. The hold-out is the headline; 5-fold out-of-fold predictions
(283 tickets, each scored by a model that never saw it) are what actually separates candidate
models, and they double as the error-analysis source. When the two disagree, the hold-out is the
noisier one.

**Why is `alpha=0.3` and not 1.0?** Laplace smoothing (`alpha=1`) is the safe default, but on
short documents it flattens the likelihoods too much and the class prior starts to dominate.
`alpha=0.3` was picked with the CV loop (never on the hold-out), and the difference it makes
here is one ticket — reported, not hidden.

**What would you do before shipping this?** Confidence-based routing (`p < 0.6 → human`, since
every observed error was low-confidence), multi-label output for multi-intent tickets, and a
cost matrix so a misrouted billing ticket is not weighted like a misrouted delivery ticket.
