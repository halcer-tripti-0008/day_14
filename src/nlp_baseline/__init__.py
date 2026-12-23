"""Day 14 - NLP foundations & text classification (classical baseline).

A dependency-free (standard library only) implementation of the classical
NLP pipeline used for ticket-description classification:

    preprocessing -> vectorizer (BoW / TF-IDF) -> classifier (NB / softmax)
    -> evaluation -> error analysis

The public classes intentionally mirror the scikit-learn API
(``fit`` / ``transform`` / ``predict`` / ``predict_proba`` / ``get_params``)
so the same experiment can be re-run with ``sklearn`` where it is available.
See ``docs/sklearn_equivalent.md``.

Why no numpy/sklearn?  This machine runs Windows Smart App Control in
enforcement mode (``VerifiedAndReputablePolicyState = 1``) which blocks the
native ``.pyd`` files shipped by numpy/scipy/sklearn/pandas
(``WinError 4551: An Application Control policy has blocked this file``).
The baseline is therefore written against the standard library so that the
reported results and the test suite are reproducible on this machine.
"""

from .preprocessing import Preprocessor, normalize, tokenize, LightStemmer, MiniLemmatizer
from .vectorizers import CountVectorizer, TfidfVectorizer
from .models import MultinomialNB, LogisticRegression, DummyClassifier
from .pipeline import Pipeline, train_test_split, stratified_kfold_indices, cross_val_score, out_of_fold_predictions
from .evaluation import (
    accuracy_score,
    confusion_matrix,
    per_class_metrics,
    classification_report,
    label_distribution,
    macro_f1_score,
    macro_precision_score,
    macro_recall_score,
    weighted_f1_score,
    misclassified_examples,
    top_features_per_class,
)
from .audit import audit_tickets, clean_tickets, AuditReport
from .dataset import (
    CLASSES,
    AMBIGUOUS_STRESS_SET,
    build_raw_dataset,
    write_csv,
    read_csv,
    load_or_create_dataset,
    load_stress_set,
    texts_and_labels,
)

__all__ = [
    "Preprocessor",
    "normalize",
    "tokenize",
    "LightStemmer",
    "MiniLemmatizer",
    "CountVectorizer",
    "TfidfVectorizer",
    "MultinomialNB",
    "LogisticRegression",
    "DummyClassifier",
    "Pipeline",
    "train_test_split",
    "stratified_kfold_indices",
    "cross_val_score",
    "out_of_fold_predictions",
    "accuracy_score",
    "confusion_matrix",
    "per_class_metrics",
    "classification_report",
    "label_distribution",
    "macro_f1_score",
    "macro_precision_score",
    "macro_recall_score",
    "weighted_f1_score",
    "misclassified_examples",
    "top_features_per_class",
    "audit_tickets",
    "clean_tickets",
    "AuditReport",
    "CLASSES",
    "AMBIGUOUS_STRESS_SET",
    "build_raw_dataset",
    "write_csv",
    "read_csv",
    "load_or_create_dataset",
    "load_stress_set",
    "texts_and_labels",
]

__version__ = "1.0.0"
