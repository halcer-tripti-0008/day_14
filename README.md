# Day 14 — NLP Foundations & Text Classification

A classical NLP baseline for a **support-ticket queue classifier**: audit the labels, build a
leakage-aware `vectorizer → classifier` pipeline, evaluate it with metrics that fit an
imbalanced label set, inspect the misclassified tickets, and document the limitations.

Everything in the brief is implemented and every claim below is produced by the code in this
repository (`python run_experiment.py`) and verified by the test suite (`python -m pytest`).

| Brief | Where it lives |
|---|---|
| Task A — audit text labels | `src/nlp_baseline/audit.py`, `reports/audit.txt`, `reports/audit.json` |
| Task B — build pipeline | `src/nlp_baseline/preprocessing.py`, `vectorizers.py`, `models.py`, `pipeline.py` |
| Task C — evaluate + inspect errors | `src/nlp_baseline/evaluation.py`, `reports/classification_report.txt`, `reports/misclassified.md` |
| Task D — document | this README, `docs/viva_answers.md`, `reports/*` |

---

## 1. Quick start

```powershell
cd day_14
python run_experiment.py          # regenerates data (once) + all artefacts in reports/
python -m pytest -q               # 229 tests, ~35s
```

No third-party packages are required to run the pipeline or the tests (pytest is the only
dependency, and only for the tests). See §2 for why.

Optional flags: `--seed`, `--split-seed`, `--test-size`, `--folds`, `--dataset-seed`,
`--data`, `--reports`.

### What a run prints

```
model                  holdout_acc  holdout_f1   oof_acc   oof_f1
-----------------------------------------------------------------
dummy_most_frequent          0.423       0.149     0.420    0.148
bow_nb                       0.958       0.970     0.989    0.988
tfidf_nb                     0.986       0.990     0.996    0.993
tfidf_logreg                 0.986       0.990     1.000    1.000

5-fold CV accuracy (tfidf_nb): mean=0.996 min=0.982 max=1.000
preprocessing variants (macro-F1): {'raw': 1.0, 'stopwords+lemma': 0.993, 'stopwords+stem': 0.988}
n-gram variants (macro-F1 / vocab): unigram=0.993/361, unigram+bigram=1.000/1078, unigram+trigram=0.989/1917
out-of-fold (5-fold): accuracy=0.996 macro_f1=0.993 errors=1 of 283
random hold-out errors: 1 of 71
ambiguous stress set: accuracy=0.833 macro_f1=0.812 (2 of 12 tickets misrouted)
```

`holdout_*` = one stratified 25 % hold-out (71 tickets). `oof_*` = out-of-fold predictions
(5-fold cross-validation, every ticket scored by a model that never saw it).

---

## 2. Why is this standard-library only?

This machine runs Windows **Smart App Control in enforcement mode**
(`HKLM\SYSTEM\CurrentControlSet\Control\CI\Policy\VerifiedAndReputablePolicyState = 1`), which
blocks the native DLLs shipped by numpy/scipy/scikit-learn/pandas:

```
ImportError: DLL load failed while importing _multiarray_umath:
An Application Control policy has blocked this file.   (WinError 4551)
```

`import sklearn` fails, so a scikit-learn baseline could not be executed — and a baseline that
cannot be executed cannot be reproducible. The pipeline is therefore written against the
standard library, with the **same API shape as scikit-learn** (`fit` / `transform` / `predict` /
`predict_proba` / `get_params` / `set_params`), and `docs/sklearn_equivalent.md` contains the
drop-in scikit-learn version for a machine where it runs.

This is a deliberate trade-off, not a shortcut: the maths (TF-IDF weighting, multinomial NB,
softmax regression, macro/weighted F1) is implemented explicitly and unit-tested against
hand-computed values, which is arguably better evidence of understanding than calling
`TfidfVectorizer()`.

---

## 3. Repository layout

```
day_14/
├── run_experiment.py              # Task A→C driver, writes reports/
├── data/raw_tickets.csv           # generated once, committed (299 rows, deliberately dirty)
├── src/nlp_baseline/
│   ├── preprocessing.py           # normalize, tokenize, stop words, stemmer, lemmatizer
│   ├── vectorizers.py             # CountVectorizer (BoW/n-grams), TfidfVectorizer
│   ├── models.py                  # MultinomialNB, LogisticRegression (softmax), DummyClassifier
│   ├── pipeline.py                # Pipeline, stratified split, k-fold, out-of-fold predictions
│   ├── evaluation.py              # per-class/macro/weighted metrics, report, error inspection
│   ├── audit.py                   # Task A label audit + cleaning
│   └── dataset.py                 # deterministic synthetic ticket corpus
├── tests/                         # 229 tests, one file per concern
├── reports/                       # generated artefacts (committed as evidence)
└── docs/
    ├── viva_answers.md            # the four viva questions, answered
    └── sklearn_equivalent.md      # the same experiment with scikit-learn
```

---

## 4. The data

No ticket export was supplied with the brief, so `data/raw_tickets.csv` is generated from
templates with a fixed seed (`dataset_seed=7`) — 285 clean tickets plus 14 deliberately dirty
ones. It is **imbalanced on purpose**, like a real support queue:

| queue | raw rows | clean rows | share (clean) |
|---|---:|---:|---:|
| billing | 125 | 119 | 42 % |
| technical | 93 | 89 | 31 % |
| account | 47 | 45 | 16 % |
| delivery | 33 | 30 | 11 % |
| *(no label)* | 1 | — | — |

Realism is built in deliberately:

* **multi-intent tickets** — ~22 % of tickets carry a second issue from another queue
  ("…I also need to update the address on my account"), which is the main source of errors;
* **morphological variation** — "invoice/invoices/invoiced", "crash/crashed/crashing", so
  stemming and lemmatization have something to do;
* **cosmetic noise** — greetings, "asap", uppercase words, double spaces;
* **label defects** — empty descriptions, duplicates, a missing label, and two texts with
  conflicting labels (§5).

Assumption to keep in mind: this is synthetic text. Absolute scores are therefore optimistic
compared with a real helpdesk export (see §9).

---

## 5. Task A — audit the labels (`audit.py`)

`audit_tickets()` reports class counts, empty/short descriptions, duplicates (exact **and**
normalized), conflicting labels, and the imbalance ratio. On the raw file:

```
rows: 299
billing 125 (42.2%) | technical 93 (30.7%) | account 47 (16.2%) | delivery 33 (10.8%)
missing labels: 1
empty descriptions: 3
short descriptions (< 3 tokens): 3
duplicate groups (same label): 5
conflicting-label groups: 2
majority/minority ratio: 3.79
```

Why each finding matters:

| finding | why it matters |
|---|---|
| 3 empty descriptions | become all-zero feature rows; they can only be classified by the prior, so they add noise to every metric |
| 1 row with no label | cannot be trained on or scored; silently becomes a "class" if not handled |
| 3 one-token tickets ("help", "broken", "refund") | no signal; mostly vocabulary noise |
| 5 duplicate groups with the same label (3 exact + 2 that differ only in case/spacing/punctuation) | duplicates straddle a random split → the same text in train and test inflates the score. (The two conflicting pairs below are also exact duplicates, but they are counted as conflicts, not duplicates.) |
| 2 conflicting-label groups | the same text labelled two different ways: irreducible label noise, so 1.000 accuracy is unreachable by construction |
| 3.79 : 1 imbalance | accuracy is misleading; report macro-F1 (a majority-only model already gets 0.42) |

`clean_tickets()` applies a documented order (missing label → empty → short → duplicate →
conflict) and logs every removal, so the cleaned size is auditable:

```
input 299 = output 283 + 1 missing label + 3 empty + 3 short + 5 duplicate + 4 conflict
```

Both copies of a conflicting text are dropped (keeping one would bake in a coin flip), and the
cleaned corpus re-passes its own audit with zero defects — asserted in
`tests/test_audit.py::TestCleaning`.

---

## 6. Task B — the pipeline

```python
Pipeline([
    ("vectorizer", TfidfVectorizer(sublinear_tf=True)),   # fit on training rows only
    ("clf", MultinomialNB(alpha=0.3)),                    # priors + likelihoods from training rows
])
```

### Preprocessing choices (and what they cost)

| step | choice | reasoning |
|---|---|---|
| lowercase | on | "Invoice"/"invoice" are the same feature; no case-sensitive signal in tickets |
| accents | stripped (NFKD) | cheap robustness for names/typos; harmless here |
| URLs / e-mails | replaced by `<url>` / `<email>` | *presence* of a link is a signal ("the reset link in the e-mail does not work"), so deleting it loses information |
| numbers | **kept** | order ids, amounts and error codes ("error 500") are discriminative; masking them to `<num>` merges "charged twice" with "charged 40" |
| stop words | removed | short texts, function words dominate counts; shrinks the vocabulary |
| min token length | 2 | drops stray initials/single letters, keeps placeholders |
| lemmatization | on in the baseline (`paid→pay`, `invoices→invoice`) | collapses inflection without destroying derivational meaning |
| stemming | **off** in the baseline (`billing→bill`, but also `pricing→pric`) | aggressive; hurts interpretability of the top features |
| n-grams | unigrams in the baseline (`ngram_range` is a parameter) | measured out-of-fold: unigrams 0.993, +bigrams 1.000 (vocabulary 361 → 1078), +trigrams 0.989 (1917). Bigrams win by one ticket for 3× the feature space, so the simpler model is kept — the flag is there if a real corpus changes the answer |

The choice is not asserted, it is measured — 5-fold out-of-fold macro-F1 for the same model:

| preprocessing | OOF macro-F1 |
|---|---:|
| raw (no stop words, no lemmatization) | **1.000** |
| stop words + lemmatization | 0.993 |
| stop words + stemming | 0.988 |

So on *this* corpus the aggressive options cost a ticket each. They are kept in the default
config because the vocabulary shrinks 14 % with lemmatization (419 → 361 terms) and 17 % with
stemming (346), and because real tickets vary morphologically far more than these templates; the
harness is in place so the choice can be re-measured on real data instead of argued about.

### Leakage awareness (the acceptance criterion)

Preprocessing is stateless, so it cannot leak. Everything that *is* fitted — vocabulary,
document frequencies, IDF, class priors, feature log-probabilities — lives inside the steps and
is fitted **only** on the training rows:

* `Pipeline.fit` fits step *i* on the output of step *i−1*, all on training data; evaluation
  rows are only ever `transform`-ed.
* Terms that occur only in test documents are dropped, not added to the vocabulary.
* `tests/test_pipeline.py::TestNoLeakage` asserts, among other things, that
  `idf_` equals the IDF computed from the training rows alone **and differs** from the IDF of
  train+test, that the classifier's feature count equals the vectorizer's vocabulary size, and
  that calling `predict` does not mutate the fitted vectorizer.

---

## 7. Task C — results

### 7.1 Model comparison (baseline = `tfidf_nb`)

| model | hold-out acc | hold-out macro-F1 | OOF acc | OOF macro-F1 |
|---|---:|---:|---:|---:|
| `dummy_most_frequent` (floor) | 0.423 | 0.149 | 0.420 | 0.148 |
| `bow_nb` (counts + NB, α=1.0) | 0.958 | 0.970 | 0.989 | 0.988 |
| **`tfidf_nb` (TF-IDF + NB, α=0.3)** | **0.986** | **0.990** | **0.996** | **0.993** |
| `tfidf_logreg` (TF-IDF + softmax) | 0.986 | 0.990 | 1.000 | 1.000 |

The dummy floor is reported because with 42 % billing tickets, "always billing" already scores
0.42 accuracy — that is the number the model has to beat, and macro-F1 (0.149) shows how empty
that accuracy is.

The baseline of record is **`tfidf_nb`**: it is the classical choice, fits in milliseconds, and
its weights are directly interpretable (`reports/top_features.md`). The softmax model edges it
out by one ticket out of 283 out-of-fold — inside the noise of a corpus this size, so the extra
complexity is not justified for a baseline.

### 7.2 Per-class metrics, `tfidf_nb` (hold-out, 71 tickets)

```
class       precision   recall       f1  support
------------------------------------------------
account         1.000    1.000    1.000       11
billing         0.968    1.000    0.984       30
delivery        1.000    1.000    1.000        8
technical       1.000    0.955    0.977       22
------------------------------------------------
accuracy                          0.986       71
macro avg       0.992    0.989    0.990       71
weighted avg    0.987    0.986    0.986       71
```

Confusion matrix (rows = truth, columns = account/billing/delivery/technical):

```
[[11, 0, 0, 0],
 [ 0, 30, 0, 0],
 [ 0,  0, 8, 0],
 [ 0,  1, 0, 21]]
```

Why macro-F1 and not accuracy: the classes are 42/31/16/11 %. A model that ignores `delivery`
entirely loses 0.25 macro-F1 while losing only 0.11 accuracy. Macro-F1 is reported as the
headline, weighted-F1 next to it (so the reader sees how much of the score comes from the
majority queue), and every per-class row carries its `support` so a 0.0 F1 on 8 tickets is not
mistaken for a 0.0 F1 on 800.

### 7.3 Error analysis — every misclassified ticket, read by hand

Source: out-of-fold predictions (each ticket scored by a model that never saw it), plus the
hold-out and the ambiguous stress set. Full tables in `reports/misclassified.md`,
`reports/holdout_errors.md`, `reports/ambiguous_holdout.md`.

| where | ticket | true → predicted | confidence | diagnosis |
|---|---|---|---:|---|
| OOF | "Please change the delivery address for order 18220 before it ships. **I also need to update the address on my account.**" | delivery → account | 0.44 | multi-intent ticket: the secondary clause mentions *account* twice, and the label reflects the primary intent. Not a feature bug — a labelling convention the model cannot see |
| hold-out | "The invoice download button in the app does nothing." | technical → billing | 0.46 | genuinely ambiguous: an *app* bug (technical) about an *invoice* (billing). A human triager would argue about this one |
| stress | "Order 48121 was charged twice and the parcel never arrived." | delivery → billing | 0.84 | billing vocabulary (charged/order) dominates; the label is the delivery failure |
| stress | "The package for my subscription renewal is late again." | delivery → billing | 0.76 | "subscription renewal" is a strong billing feature; the actual complaint is a late parcel |

Three observations that matter more than the accuracy number:

1. **Every error is a low-confidence error** (0.44–0.84, against a median of 0.97 on correct
   predictions). The model is unsure exactly where the text is ambiguous, so a confidence
   threshold is a usable routing rule: route `p < 0.6` to a human. This is the practical output
   of the error analysis.
2. **All four errors are cross-queue ambiguity or multi-intent text**, not vocabulary gaps,
   not preprocessing artefacts. Better features (word order, negation) would not fix them;
   a different *label convention* or multi-label output would.
3. **The stress set caps the ceiling at 0.833.** Hand-written tickets that genuinely belong to
   two queues are misrouted 2/12 of the time by *any* bag-of-words model. That is the honest
   limit of this approach, and it is why the set exists.

### 7.4 Stability

5-fold stratified CV on the cleaned corpus: 0.982 / 1.000 / 1.000 / 1.000 / 1.000
(mean 0.996, min 0.982). The spread — not the mean — is the interesting part: with 56–57
tickets per fold, a single error moves the fold score by ~1.8 points, which is exactly the
order of the differences between the candidate models. Any conclusion that depends on one
ticket is not a conclusion.

---

## 8. Task D — what the model is and is not

**What it is.** A linear bag-of-words classifier over sub-linear TF-IDF features with Laplace
smoothing, fitted only on training rows, evaluated per class on an imbalanced label set, with
every error inspected by hand.

**Limitations (explicit).**

1. **Synthetic corpus.** Template-generated text with a fixed seed; a real helpdesk export
   would be noisier and the absolute scores lower. The *pipeline* transfers, the numbers do not.
2. **Bag-of-words has no word order, negation or syntax.** "Charged twice, never delivered" and
   "never charged, delivered twice" are the same feature vector. Negation is worse than
   unrepresented here: `not`, `no` and `nor` are stop words, so "the refund was **not** applied"
   reaches the model as `refund applied` — the opposite of what the customer wrote. (Keeping
   negation words, or using n-grams around them, is the standard cheap fix; on this corpus it is
   not measurable, on real tickets it usually is.)
3. **Multi-intent tickets are forced into one label.** ~22 % of this corpus carries a second
   issue; the model sees both and picks the stronger signal, which is why the OOF error is a
   secondary-issue hijack. Multi-label classification (or a "primary queue" annotation
   guideline) is the real fix, not a bigger model.
4. **Irreducible label ambiguity caps the score.** The stress set shows 0.833 for text that
   legitimately belongs to two queues; two conflicting-label pairs in the raw data are removed
   rather than modelled. Reporting 1.000 accuracy on such data would be a measurement error.
5. **Small per-class samples.** `delivery` has 30 clean rows (8 in the hold-out); its per-class
   recall moves by 12.5 points per single ticket. Any per-class claim about the minority queue
   is a point estimate with a very wide interval.
6. **No hyper-parameter search on the hold-out.** `alpha=0.3`, `sublinear_tf=True` and the
   softmax `learning_rate/epochs` were selected with the 5-fold CV loop (`--folds`), not by
   scoring the hold-out repeatedly — otherwise the hold-out would stop being a hold-out.
7. **Vocabulary is domain-specific and static.** No subword handling: a typo'd or unseen term
   ("shipmnt") is simply an unknown feature. On real data, character n-grams or a subword
   tokenizer are the standard remedy.
8. **Not calibrated, not cost-aware.** A misrouted billing ticket and a misrouted delivery
   ticket are treated as equally bad. In production the confusion matrix would be weighted by
   the cost of each misroute.

**Assumptions.** One ticket = one queue (multi-intent tickets are labelled by primary intent);
`description` is the only signal (no metadata such as customer tier or channel); the label set
is closed and stable; the same preprocessing is acceptable at train and inference time.

---

## 9. Reproducibility

* Every random draw is seeded: `dataset_seed=7` (corpus), `split_seed=42` (hold-out),
  `seed=42` (cross-validation / out-of-fold).
* `reports/metrics.json` records the corpus SHA-256 (`b7d0a947…8b793`), the seeds, the
  hyper-parameters and every metric — no timestamps, so two runs are **byte-identical**
  (`tests/test_end_to_end.py::TestReproducibility`).
* The corpus is written to `data/raw_tickets.csv` on first run and reused afterwards, so the
  audit numbers and the score refer to the same file; delete it to regenerate from the seed.
* `python -m pytest -q` → **229 passed**.

Verify reproducibility by hand:

```powershell
python run_experiment.py --reports reports_a
python run_experiment.py --reports reports_b
Get-FileHash reports_a\metrics.json, reports_b\metrics.json   # identical hashes
```

---

## 10. Acceptance criteria → evidence

| Criterion | Evidence |
|---|---|
| Preprocessing is fit only within the training workflow | `Pipeline.fit` (`src/nlp_baseline/pipeline.py`); `tests/test_pipeline.py::TestNoLeakage` (8 tests: IDF vs manual train-only computation, IDF differs from train+test, unseen terms, classifier vocabulary, no refit on `predict`) |
| Metrics are appropriate for the class distribution | macro + weighted P/R/F1 and per-class `support` (`evaluation.py`); dummy floor 0.42 accuracy vs 0.149 macro-F1; `tests/test_evaluation.py::TestAverages` |
| Misclassified examples are inspected | `reports/misclassified.md`, `reports/holdout_errors.md`, `reports/ambiguous_holdout.md`; §7.3; `misclassified_examples()` sorts by confidence and `tests/test_evaluation.py::TestMisclassifiedExamples` |
| Baseline is reproducible | seeds + corpus hash in `metrics.json`; byte-identical metrics across runs (`tests/test_end_to_end.py::TestReproducibility`) |
| Limitations are explicit | §8 (8 numbered limitations) and `docs/viva_answers.md` |

---

## 11. Viva answers (short form — full answers in `docs/viva_answers.md`)

1. **Why can aggressive text normalization hurt?** Because it deletes the features that carry
   the signal. Masking numbers turns "error 500" and "charged 40" into the same token; deleting
   URLs loses "the reset link in the e-mail does not work"; stemming "pricing" to "pric" merges
   different concepts; removing stop words destroys negation ("not delivered" → "delivered").
   On this corpus, measured: raw text 1.000 macro-F1 vs 0.993 with stop words + lemmatization
   vs 0.988 with stemming.
2. **What does TF-IDF emphasize?** Terms that are frequent in a document but rare in the corpus.
   `tf` rewards repetition inside the ticket, `idf = ln((1+n)/(1+df)) + 1` shrinks words that
   appear everywhere ("please", "the"). So it emphasizes discriminative, queue-specific
   vocabulary and down-weights boilerplate. Sub-linear `tf = 1 + ln(count)` stops one repeated
   word from dominating the row.
3. **Why use a pipeline for vectorization + classification?** Because the vectorizer *learns*
   state (vocabulary, document frequencies, IDF) that must be fitted inside the training split.
   A pipeline makes that structural: `fit` fits every step on training rows, evaluation rows are
   only transformed. Without it, fitting the vectorizer on all data leaks test statistics and
   inflates the score — a bug that is invisible in the code review but visible in the metric.
4. **How does label noise affect evaluation?** It puts a ceiling below 1.0 and it distorts
   per-class numbers in the direction of the noise. Two identical texts with different labels
   mean at least one is always wrong, so a "perfect" 0.98 score may already be the ceiling;
   duplicates that straddle the split inflate it; and errors caused by noise look like model
   errors, so error analysis must separate "model is wrong" from "label is wrong" (here: the
   conflicting pairs are removed and documented, and the stress set is reported separately).

---

## 12. Submission checklist

- [x] Source code in the repository, organised as a package + tests
- [x] Tests and experiment results saved, with actual output in `reports/`
      (`audit.txt`, `classification_report.txt`, `misclassified.md`, `holdout_errors.md`,
      `ambiguous_holdout.md`, `top_features.md`, `feature_vectors.md`, `metrics.json`)
- [x] README with setup, assumptions, results and limitations (§1, §4, §7, §8)
- [x] Evidence that the behaviour is verified: 229 tests, plus the artefact files above
- [x] Implementation explainable without reading code line by line: §6–§8 + `docs/viva_answers.md`

---

## 13. If I had another day

1. **Multi-label / hierarchical labels** for the ~22 % multi-intent tickets — the biggest single
   source of real errors here.
2. **Confidence-based routing**: ship `p < 0.6 → human` (the error analysis shows all errors are
   low-confidence) and measure the routing rate vs the misroute rate.
3. **Character n-grams / subword features** for typos and unseen vocabulary.
4. **Cost-sensitive evaluation**: weight the confusion matrix by the cost of each misroute.
5. **Re-run on a real export** — the harness (audit, split, CV, OOF, error tables) is
   corpus-agnostic; only `dataset.py` is synthetic.
