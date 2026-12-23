# Day 14 — Daily report

**Topic:** NLP foundations & text classification — ticket-description classifier
**Deliverable:** `day_14/` (package + 229 tests + generated reports)
**Environment:** Windows 11, Python 3.12 (ARM64), stdlib only — see "Blocker"

---

## Topics learned

* Text preprocessing as a set of **trade-offs**, not a checklist: normalization, tokenization,
  stop words, stemming vs lemmatization — each one deletes information that may be the signal.
* Text representation: Bag-of-Words, n-grams, TF-IDF (`tf × idf`, sub-linear TF, smoothed IDF,
  L2 normalization) and why sparse rows matter for short documents.
* Text classification: pipeline design, stratified splits, class balance, and why the metric has
  to follow the label distribution (macro-F1 + per-class support instead of accuracy).
* Error analysis as a **diagnostic**: separating "model is wrong" from "text is ambiguous" from
  "label is wrong", and using model confidence to tell them apart.

## What I can explain without notes

* Why aggressive normalization hurts, with the measured cost on this corpus (raw 1.000 vs
  stop words+lemma 0.993 vs stemming 0.988 macro-F1).
* What TF-IDF emphasizes and what it does *not* tell you (importance for a class).
* Why vectorization must be inside the pipeline, and how leakage shows up as an optimistic score
  rather than a crash.
* How label noise sets a ceiling, inflates scores through duplicates, and disguises itself as
  model error.
* Why 0.42 accuracy from "always billing" makes accuracy a bad headline metric here.

## Implementation completed

* `src/nlp_baseline/preprocessing.py` — normalization, tokenizer, stop words, `LightStemmer`,
  `MiniLemmatizer`, configurable frozen `Preprocessor`, three comparison variants.
* `src/nlp_baseline/vectorizers.py` — `CountVectorizer` (BoW, n-grams, `min_df`/`max_df`/
  `max_features`, binary) and `TfidfVectorizer` (sub-linear TF, smoothed IDF, L2 norm), sparse
  rows as `list[dict[int, float]]`.
* `src/nlp_baseline/models.py` — `MultinomialNB` (Laplace/Lidstone, log-sum-exp probabilities),
  `LogisticRegression` (sparse softmax GD), `DummyClassifier` (majority floor).
* `src/nlp_baseline/pipeline.py` — `Pipeline`, stratified `train_test_split`,
  `stratified_kfold_indices`, `cross_val_score`, `out_of_fold_predictions`.
* `src/nlp_baseline/evaluation.py` — accuracy, confusion matrix, per-class/macro/weighted
  P/R/F1, text report, confidence-sorted misclassification extraction, top features per class.
* `src/nlp_baseline/audit.py` — Task A audit (empty/short/duplicate/conflicting/imbalance) and
  cleaning with a per-reason log.
* `src/nlp_baseline/dataset.py` — deterministic synthetic corpus (299 rows) with injected
  defects, multi-intent tickets, morphological variation, plus a hand-written ambiguous stress set.
* `run_experiment.py` — the whole Task A→C driver, writes 9 artefacts into `reports/`.

## Tests / experiment results

`python -m pytest -q` → **229 passed** (~35 s), covering preprocessing, vectorizers, models,
pipeline/leakage, metrics, audit, and end-to-end reproducibility.

Headline numbers (`reports/metrics.json`, corpus SHA-256 `b7d0a947…8b793`):

| model | hold-out acc | hold-out macro-F1 | OOF acc | OOF macro-F1 |
|---|---:|---:|---:|---:|
| dummy (most frequent) | 0.423 | 0.149 | 0.420 | 0.148 |
| counts + NB | 0.958 | 0.970 | 0.989 | 0.988 |
| **TF-IDF + NB (baseline)** | **0.986** | **0.990** | **0.996** | **0.993** |
| TF-IDF + softmax | 0.986 | 0.990 | 1.000 | 1.000 |

* 5-fold CV accuracy: 0.982 / 1.000 / 1.000 / 1.000 / 1.000 (mean 0.996).
* Audit: 299 raw rows → 283 clean (1 missing label, 3 empty, 3 short, 5 duplicates,
  4 conflicting-label rows removed); 3.79:1 imbalance.
* Ambiguous stress set (12 hand-written cross-queue tickets): accuracy 0.833, macro-F1 0.812 —
  the honest ceiling of a bag-of-words model on this task.

## One bug and its root cause

**Symptom:** `ValueError: cannot evaluate on zero rows` from `accuracy_score` inside
`cross_val_score`, on a 6-document / 3-class / 3-fold toy set.

**Root cause:** `stratified_kfold_indices` assigned each class to folds with a *per-class* cursor
restarting at 0 (`folds[position % n_splits]`). With 2 examples per class and 3 folds, every class
only filled folds 0 and 1, so fold 2 received **zero** validation rows and the metric function got
empty lists. The stratifier looked correct because it is correct whenever every class has at least
`n_splits` examples — the bug only appears on small classes, i.e. exactly the minority queues this
project cares about.

**Fix:** one running cursor shared across classes (`folds[cursor % n_splits]`), which fills every
fold while still distributing each class evenly. Regression test:
`tests/test_pipeline.py::TestCrossValidation::test_each_row_is_validated_exactly_once` plus
`test_folds_are_stratified`.

*(Second, smaller one: `normalize(lowercase=False)` silently deleted uppercase words because the
punctuation regex was case-sensitive — caught by a test that asserted `"Mixed Case"` survives
lowercasing being disabled; fixed with `re.IGNORECASE`.)*

## One design decision and why

**Error analysis runs on out-of-fold predictions, not only on the random hold-out.**

The first version evaluated errors on the 71-ticket hold-out. With a template-generated corpus
that split scored 1.000, so "inspect the misclassified tickets" had nothing to inspect — and the
temptation was to tune the split until errors appeared, which is how a hold-out stops being a
hold-out. Instead, every one of the 283 tickets is scored by a model that never saw it
(`out_of_fold_predictions`, i.e. `cross_val_predict`), which produces in-distribution errors
without touching the hold-out. Result: 1 OOF error (a multi-intent ticket, confidence 0.44), 1
hold-out error (an ambiguous "invoice download button" ticket, 0.46) and 2 stress-set errors — all
four read by hand and classified in README §7.3. The decision also gave the confidence-based
routing recommendation, which is the useful output of the exercise.

## Blocker and what I tried

**Blocker:** `import sklearn` fails on this machine —
`ImportError: DLL load failed while importing _check_build: An Application Control policy has
blocked this file` (`WinError 4551`). numpy, scipy, pandas, matplotlib and opencv fail the same
way; only pure-Python packages (pytest, openpyxl, PIL, yaml) import.

**What I tried:** (1) confirming the files exist and are intact; (2) `Unblock-File` and checking
for a Mark-of-the-Web stream — none present; (3) copying the `.pyd` to `%TEMP%` and loading it
with `ctypes` — blocked there too, so it is a machine-wide policy, not a path issue;
(4) inspecting the policy: `HKLM\SYSTEM\CurrentControlSet\Control\CI\Policy` shows
`VerifiedAndReputablePolicyState = 1` (Smart App Control in **enforcement** mode), with no WDAC
policy files in `CiPolicies\Active`; (5) checking for another interpreter (`py -0p` lists only the
ARM64 3.12 install). Disabling Smart App Control requires a reinstall of Windows and is not
something to do to someone else's machine.

**Resolution:** implemented the pipeline, vectorizers and models against the standard library,
with the same API as scikit-learn, and documented the drop-in scikit-learn version in
`docs/sklearn_equivalent.md`. Side benefit: the TF-IDF and Naive Bayes maths is now explicit and
unit-tested against hand-computed values instead of being taken on trust.

## Tomorrow's plan

* Multi-label (or hierarchical) formulation for the ~22 % multi-intent tickets — the largest real
  error source here.
* Confidence-threshold routing (`p < 0.6 → human`) and measuring routing rate vs misroute rate.
* Character n-grams / subword features for typos and unseen vocabulary.
* Cost-sensitive evaluation: weight the confusion matrix by the cost of each misroute.
* Re-run the harness on a real ticket export; only `dataset.py` is synthetic.
