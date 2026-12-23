# The same experiment with scikit-learn

The project runs without scikit-learn because Windows **Smart App Control** blocks the native
DLLs on this machine (`WinError 4551`), see README §2. On a machine where scikit-learn imports
normally, the identical experiment is the code below — the module names and semantics were
chosen so the swap is mechanical.

## Class-by-class mapping

| this project | scikit-learn |
|---|---|
| `Preprocessor.transform_document` | `TfidfVectorizer(tokenizer=..., preprocessor=...)` or a custom `FunctionTransformer` |
| `CountVectorizer(ngram_range, min_df, max_df, max_features, binary)` | `sklearn.feature_extraction.text.CountVectorizer` (same parameter names) |
| `TfidfVectorizer(sublinear_tf, smooth_idf, norm)` | `sklearn.feature_extraction.text.TfidfVectorizer` (same parameter names, same IDF formula) |
| `MultinomialNB(alpha, fit_prior)` | `sklearn.naive_bayes.MultinomialNB` |
| `LogisticRegression(learning_rate, epochs, l2)` | `sklearn.linear_model.LogisticRegression(C=1/l2, max_iter=...)` |
| `DummyClassifier(strategy="most_frequent")` | `sklearn.dummy.DummyClassifier` |
| `Pipeline(steps)` + `get_params`/`set_params` | `sklearn.pipeline.Pipeline` |
| `train_test_split(..., stratify=True)` | `sklearn.model_selection.train_test_split(..., stratify=y)` |
| `stratified_kfold_indices` | `sklearn.model_selection.StratifiedKFold` |
| `out_of_fold_predictions` | `sklearn.model_selection.cross_val_predict` |
| `per_class_metrics` / `classification_report` | `sklearn.metrics.classification_report`, `precision_recall_fscore_support` |
| `confusion_matrix` | `sklearn.metrics.confusion_matrix` |
| `audit_tickets` / `clean_tickets` | no equivalent — hand-written (that is the point of Task A) |

## Runnable script

```python
"""Day 14 baseline with scikit-learn (equivalent to run_experiment.py)."""
import re
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import (
    StratifiedKFold, cross_val_predict, cross_validate, train_test_split,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

URL = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
NOISE = re.compile(r"[^a-z0-9<>]+")


def clean_text(text: str) -> str:
    """Same conservative normalization as preprocessing.normalize()."""
    text = URL.sub(" <url> ", text)
    text = EMAIL.sub(" <email> ", text)
    text = text.lower()
    return " ".join(NOISE.sub(" ", text).split())


df = pd.read_csv("data/raw_tickets.csv")
df["description"] = df["description"].fillna("").astype(str)
df["clean"] = df["description"].map(clean_text)

# --- Task A: the audit rules of audit.py, expressed in pandas -----------------
df = df[df["label"].notna() & (df["label"] != "")]
df = df[df["clean"].str.split().str.len() >= 3]          # drop empty / too short
df = df.drop_duplicates(subset="clean", keep="first")     # drop normalized duplicates
conflicts = df.groupby("clean")["label"].nunique()
df = df[~df["clean"].isin(conflicts[conflicts > 1].index)]  # drop conflicting labels

X, y = df["description"], df["label"]

# --- Task B: leakage-aware pipeline ------------------------------------------
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        sublinear_tf=True,
        lowercase=False,          # already lowercased in clean_text
        strip_accents=None,
        token_pattern=r"(?u)<[a-z]+>|[a-z0-9]+",
        stop_words="english",
        min_df=1,
    )),
    ("nb", MultinomialNB(alpha=0.3)),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_test)

print(classification_report(y_test, predictions, digits=3))
print(confusion_matrix(y_test, predictions, labels=sorted(y.unique())))

# --- Task C: out-of-fold error analysis -------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = cross_val_predict(pipeline, X, y, cv=cv)
print("out-of-fold macro-F1:", f1_score(y, oof, average="macro"))

errors = pd.DataFrame({
    "text": X, "true": y, "pred": oof,
    "confidence": cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba").max(axis=1),
})
print(errors[errors["true"] != errors["pred"]].sort_values("confidence", ascending=False))

# --- comparison models -------------------------------------------------------
for name, clf in {
    "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
    "tfidf_logreg": LogisticRegression(C=1e4, max_iter=1000),
}.items():
    model = Pipeline([("tfidf", TfidfVectorizer(sublinear_tf=True, stop_words="english")), ("clf", clf)])
    scores = cross_validate(model, X, y, cv=cv, scoring=["accuracy", "f1_macro"])
    print(name, {k: v.mean().round(3) for k, v in scores.items() if k.startswith("test_")})
```

## Where the numbers will differ, and why

1. **Preprocessing is not identical.** scikit-learn has no lemmatizer/stemmer built in and no
   placeholder substitution; `stop_words="english"` is a different list from the one in
   `preprocessing.py`. Expect a small difference in score, not a different conclusion.
2. **Tokenizer.** The `token_pattern` above keeps single characters unless changed; the project's
   `Preprocessor(min_token_len=2)` drops them.
3. **`max_df`/`min_df` rounding.** scikit-learn truncates float thresholds; this project rounds
   `min_df` up and `max_df` down (documented in `vectorizers.py`).
4. **TF-IDF.** Formulas match (`sublinear_tf`, smoothed IDF, L2 norm), so the feature matrices are
   numerically equivalent for identical tokenization.
5. **Softmax regression.** scikit-learn's `LogisticRegression` uses lbfgs by default; the project
   uses sparse full-batch gradient descent with a decaying learning rate, so convergence paths —
   and therefore borderline predictions — can differ slightly.
