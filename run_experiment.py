"""Task B + C + D driver: audit -> pipeline -> evaluate -> error analysis.

Run:  python run_experiment.py            (writes everything under reports/)
      python run_experiment.py --help

The script is deterministic: same data + same seed => byte-identical
``reports/metrics.json``.  That is what "baseline is reproducible" means here,
and ``tests/test_end_to_end.py`` asserts it by running the experiment twice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nlp_baseline import (  # noqa: E402  (path bootstrap above)
    CLASSES,
    CountVectorizer,
    DummyClassifier,
    LogisticRegression,
    MultinomialNB,
    Pipeline,
    Preprocessor,
    TfidfVectorizer,
    accuracy_score,
    audit_tickets,
    classification_report,
    clean_tickets,
    confusion_matrix,
    cross_val_score,
    label_distribution,
    load_or_create_dataset,
    load_stress_set,
    macro_f1_score,
    macro_precision_score,
    macro_recall_score,
    misclassified_examples,
    per_class_metrics,
    texts_and_labels,
    top_features_per_class,
    weighted_f1_score,
)
from nlp_baseline.dataset import write_csv  # noqa: E402,F401  (re-exported for tests)
from nlp_baseline.pipeline import (  # noqa: E402
    out_of_fold_predictions,
    stratified_kfold_indices,
    train_test_split,
)

DEFAULT_PREPROCESSOR = Preprocessor(
    lowercase=True,
    strip_accents=True,
    replace_placeholders=True,
    keep_numbers=True,
    remove_stopwords=True,
    min_token_len=2,
    lemmatize=True,
    stem=False,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _round(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def _model_block(y_true, y_pred, labels) -> Dict[str, object]:
    metrics = per_class_metrics(y_true, y_pred, labels)
    matrix_labels, matrix = confusion_matrix(y_true, y_pred, labels)
    return {
        "accuracy": _round(accuracy_score(y_true, y_pred)),
        "macro_precision": _round(macro_precision_score(y_true, y_pred, labels)),
        "macro_recall": _round(macro_recall_score(y_true, y_pred, labels)),
        "macro_f1": _round(macro_f1_score(y_true, y_pred, labels)),
        "weighted_f1": _round(weighted_f1_score(y_true, y_pred, labels)),
        "per_class": {
            str(label): {
                "precision": _round(values["precision"]),
                "recall": _round(values["recall"]),
                "f1": _round(values["f1"]),
                "support": int(values["support"]),
            }
            for label, values in metrics.items()
        },
        "confusion_matrix": {"labels": [str(x) for x in matrix_labels], "matrix": matrix},
    }


def tfidf_nb_pipeline(preprocessor: Preprocessor = DEFAULT_PREPROCESSOR) -> Pipeline:
    """The nominated baseline: sub-linear TF-IDF + multinomial NB (alpha=0.3)."""
    return Pipeline(
        [
            ("vectorizer", TfidfVectorizer(preprocessor=preprocessor, sublinear_tf=True)),
            ("clf", MultinomialNB(alpha=0.3)),
        ]
    )


def model_factories(preprocessor: Preprocessor = DEFAULT_PREPROCESSOR) -> Dict[str, object]:
    """Zero-argument factories, so cross-validation always gets a fresh model."""
    return {
        "dummy_most_frequent": lambda: Pipeline(
            [("vectorizer", CountVectorizer(preprocessor=preprocessor)), ("clf", DummyClassifier())]
        ),
        "bow_nb": lambda: Pipeline(
            [
                ("vectorizer", CountVectorizer(preprocessor=preprocessor)),
                ("clf", MultinomialNB(alpha=1.0)),
            ]
        ),
        "tfidf_nb": lambda: tfidf_nb_pipeline(preprocessor),
        "tfidf_logreg": lambda: Pipeline(
            [
                ("vectorizer", TfidfVectorizer(preprocessor=preprocessor, sublinear_tf=True)),
                ("clf", LogisticRegression(learning_rate=5.0, epochs=300, l2=1e-4)),
            ]
        ),
    }


def build_models(preprocessor: Preprocessor = DEFAULT_PREPROCESSOR) -> Dict[str, object]:
    """The four models compared in the report (a fresh instance each time)."""
    return {name: factory() for name, factory in model_factories(preprocessor).items()}


def _variant_scores(texts, labels, seed: int, n_splits: int = 5) -> Dict[str, float]:
    """Task D evidence: does stemming/lemmatization actually help here?

    Measured out-of-fold (5-fold macro-F1) rather than on the single hold-out,
    because a 71-row hold-out is too small to separate the variants.
    """
    from nlp_baseline.preprocessing import build_variants

    scores: Dict[str, float] = {}
    for name, preprocessor in build_variants().items():
        predictions, _ = out_of_fold_predictions(
            lambda p=preprocessor: tfidf_nb_pipeline(p),
            texts,
            labels,
            n_splits=n_splits,
            random_state=seed,
        )
        scores[name] = _round(macro_f1_score(labels, predictions, CLASSES))
    return scores


def _ngram_scores(texts, labels, seed: int, n_splits: int = 5) -> Dict[str, Dict[str, float]]:
    """Evidence for the n-gram choice: OOF macro-F1 and vocabulary size per range."""
    options = {
        "unigram": (1, 1),
        "unigram+bigram": (1, 2),
        "unigram+trigram": (1, 3),
    }
    scores: Dict[str, Dict[str, float]] = {}
    for name, ngram_range in options.items():
        predictions, _ = out_of_fold_predictions(
            lambda ng=ngram_range: Pipeline(
                [
                    (
                        "vectorizer",
                        TfidfVectorizer(
                            preprocessor=DEFAULT_PREPROCESSOR,
                            sublinear_tf=True,
                            ngram_range=ng,
                        ),
                    ),
                    ("clf", MultinomialNB(alpha=0.3)),
                ]
            ),
            texts,
            labels,
            n_splits=n_splits,
            random_state=seed,
        )
        # vocabulary size is descriptive (fit on the cleaned corpus, not used for selection)
        vocabulary = TfidfVectorizer(
            preprocessor=DEFAULT_PREPROCESSOR, ngram_range=ngram_range
        ).fit(texts)
        scores[name] = {
            "macro_f1": _round(macro_f1_score(labels, predictions, CLASSES)),
            "vocabulary_size": len(vocabulary.vocabulary_),
        }
    return scores


def _feature_vector_sample(texts, labels, preprocessor) -> str:
    """Task 'inspect feature vectors': show one sparse row as humans see it."""
    vectorizer = TfidfVectorizer(preprocessor=preprocessor, sublinear_tf=True)
    rows = vectorizer.fit_transform(texts)
    names = vectorizer.get_feature_names_out()

    lines = [
        "# Feature vector inspection",
        "",
        f"vocabulary size: {len(names)}",
        f"document frequency of the 10 most common terms: "
        f"{sorted(vectorizer.document_frequencies_.items(), key=lambda kv: -kv[1])[:10]}",
        "",
    ]
    for index in range(min(3, len(texts))):
        row = rows[index]
        weighted = sorted(row.items(), key=lambda kv: -kv[1])[:8]
        lines.append(f"## ticket {index} (label: {labels[index]})")
        lines.append(f"text: {texts[index]}")
        lines.append(f"tokens: {preprocessor.transform_document(texts[index])}")
        lines.append(f"non-zero features: {len(row)} / {len(names)}")
        lines.append("top weighted features:")
        for feature, value in weighted:
            lines.append(f"  {names[feature]:<22} {value:.4f}")
        lines.append("")
    return "\n".join(lines)


def _misclassified_markdown(
    errors: List[Dict[str, object]],
    *,
    heading: str = "Misclassified tickets",
    empty_note: str = "no misclassifications in this evaluation",
    level: int = 1,
) -> str:
    lines = [
        f"{'#' * level} {heading}",
        "",
        "Sorted by model confidence: the top rows are the ones worth reading first,",
        "because a confident mistake usually means label noise or genuinely",
        "ambiguous text rather than a weak feature.",
        "",
        "| # | true | predicted | confidence | text |",
        "|---|------|-----------|-----------:|------|",
    ]
    for error in errors:
        text = str(error["text"]).replace("|", "\\|")
        if len(text) > 160:
            text = text[:157] + "..."
        lines.append(
            f"| {error['index']} | {error['true_label']} | {error['predicted_label']} "
            f"| {error['confidence']:.3f} | {text} |"
        )
    if not errors:
        lines.append(f"| - | - | - | - | {empty_note} |")

    pairs: Dict[str, int] = {}
    for error in errors:
        key = f"{error['true_label']} -> {error['predicted_label']}"
        pairs[key] = pairs.get(key, 0) + 1
    lines.extend(["", "## Confusion buckets", ""])
    if pairs:
        for key, count in sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"- `{key}`: {count}")
    else:
        lines.append("- none")
    return "\n".join(lines)


def run(
    data_path: Path,
    reports_dir: Path,
    seed: int = 42,
    split_seed: int = 42,
    test_size: float = 0.25,
    n_splits: int = 5,
    dataset_seed: int = 7,
) -> Dict[str, object]:
    """Execute the whole experiment and write the report artefacts."""
    data_path = Path(data_path)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = load_or_create_dataset(data_path, seed=dataset_seed)

    # ---------------------------------------------------------------- Task A
    audit = audit_tickets(raw_rows)
    (reports_dir / "audit.txt").write_text(audit.render(), encoding="utf-8")
    (reports_dir / "audit.json").write_text(
        json.dumps(audit.as_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )

    clean_rows, cleaning_log = clean_tickets(raw_rows)
    texts, labels = texts_and_labels(clean_rows)
    post_audit = audit_tickets(clean_rows)

    # ---------------------------------------------------------------- Task B
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=split_seed, stratify=True
    )

    models = build_models(DEFAULT_PREPROCESSOR)
    factories = model_factories(DEFAULT_PREPROCESSOR)
    results: Dict[str, object] = {}
    reports: Dict[str, str] = {}
    predictions: Dict[str, List[str]] = {}
    probabilities: Dict[str, List[List[float]]] = {}

    for name, model in models.items():
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        predictions[name] = y_pred
        if hasattr(model.steps[-1][1], "predict_proba"):
            probabilities[name] = model.predict_proba(x_test)
        results[name] = _model_block(y_test, y_pred, CLASSES)
        reports[name] = classification_report(y_test, y_pred, CLASSES)

    # ---------------------------------------------------------------- Task C
    best_name = "tfidf_nb"
    best_model = models[best_name]
    holdout_errors = misclassified_examples(
        x_test,
        y_test,
        predictions[best_name],
        probabilities=probabilities.get(best_name),
        classes=best_model.classes_,
        max_examples=15,
    )

    # Out-of-fold predictions: every ticket is classified by a model that never
    # saw it, which is the honest source for error analysis on a small corpus.
    oof_predictions, oof_probabilities = out_of_fold_predictions(
        lambda: tfidf_nb_pipeline(DEFAULT_PREPROCESSOR),
        texts,
        labels,
        n_splits=n_splits,
        random_state=seed,
        with_probabilities=True,
    )
    oof_errors = misclassified_examples(
        texts,
        labels,
        oof_predictions,
        probabilities=oof_probabilities,
        classes=list(CLASSES),
        max_examples=15,
    )
    oof_metrics = {
        "accuracy": _round(accuracy_score(labels, oof_predictions)),
        "macro_f1": _round(macro_f1_score(labels, oof_predictions, CLASSES)),
        "weighted_f1": _round(weighted_f1_score(labels, oof_predictions, CLASSES)),
        "per_class": {
            str(label): {
                "precision": _round(values["precision"]),
                "recall": _round(values["recall"]),
                "f1": _round(values["f1"]),
                "support": int(values["support"]),
            }
            for label, values in per_class_metrics(labels, oof_predictions, CLASSES).items()
        },
    }

    (reports_dir / "classification_report.txt").write_text(
        "\n\n".join(
            f"### {name}\n{reports[name]}\n\nconfusion matrix "
            f"({', '.join(results[name]['confusion_matrix']['labels'])}):\n"
            + "\n".join("  " + str(row) for row in results[name]["confusion_matrix"]["matrix"])
            for name in models
        ),
        encoding="utf-8",
    )
    (reports_dir / "misclassified.md").write_text(
        "# Misclassified tickets (Task C error analysis)\n\n"
        f"Source: out-of-fold predictions (5-fold CV, seed {seed}) - every ticket below\n"
        "was classified by a model that never saw it, so these are in-distribution\n"
        "errors, not artefacts of one lucky split.\n\n"
        f"- out-of-fold accuracy: {oof_metrics['accuracy']:.3f}\n"
        f"- out-of-fold macro-F1: {oof_metrics['macro_f1']:.3f}\n"
        f"- errors: {len(oof_errors)} of {len(texts)} tickets\n\n"
        + _misclassified_markdown(
            oof_errors, heading="Out-of-fold errors", empty_note="no out-of-fold errors"
        ).split("\n", 1)[1].lstrip("\n"),
        encoding="utf-8",
    )
    (reports_dir / "holdout_errors.md").write_text(
        "# Misclassified tickets on the random hold-out\n\n"
        f"- hold-out rows: {len(x_test)}\n"
        f"- errors: {len(holdout_errors)}\n\n"
        + _misclassified_markdown(
            holdout_errors,
            heading="Hold-out errors",
            empty_note="no hold-out errors",
            level=2,
        ).split("\n", 1)[1].lstrip("\n"),
        encoding="utf-8",
    )
    (reports_dir / "feature_vectors.md").write_text(
        _feature_vector_sample(x_train, y_train, DEFAULT_PREPROCESSOR), encoding="utf-8"
    )

    # -------------------------------------- stress set (ambiguity, not noise)
    stress_rows = load_stress_set()
    stress_texts, stress_labels = texts_and_labels(stress_rows)
    stress_pred = best_model.predict(stress_texts)
    stress_proba = best_model.predict_proba(stress_texts)
    stress_errors = misclassified_examples(
        stress_texts,
        stress_labels,
        stress_pred,
        probabilities=stress_proba,
        classes=best_model.classes_,
        max_examples=20,
    )
    stress_block = _model_block(stress_labels, stress_pred, CLASSES)
    (reports_dir / "ambiguous_holdout.md").write_text(
        "# Ambiguous stress set (tfidf_nb)\n\n"
        "Hand-written tickets that could defensibly be routed to two queues. The set is\n"
        "never used for training or hyper-parameter selection; it exists to show the\n"
        "ceiling of a bag-of-words model and to make label ambiguity concrete.\n\n"
        f"- rows: {len(stress_texts)}\n"
        f"- accuracy: {stress_block['accuracy']:.3f}\n"
        f"- macro-F1: {stress_block['macro_f1']:.3f}\n\n"
        "```\n"
        + classification_report(stress_labels, stress_pred, CLASSES)
        + "\n```\n\n"
        + _misclassified_markdown(
            stress_errors,
            heading="Misclassified stress tickets",
            empty_note="no stress-set errors",
            level=2,
        ),
        encoding="utf-8",
    )

    importance = top_features_per_class(best_model, n=10)
    top_features_md = ["# Top features per class (tfidf_nb)", ""]
    for label, features in importance.items():
        top_features_md.append(f"## {label}")
        for feature, weight in features:
            top_features_md.append(f"- `{feature}` ({weight:+.4f})")
        top_features_md.append("")
    (reports_dir / "top_features.md").write_text("\n".join(top_features_md), encoding="utf-8")

    # ------------------------------------------- cross-validation (stability)
    cv_scores = cross_val_score(
        lambda: Pipeline(
            [
                ("vectorizer", TfidfVectorizer(preprocessor=DEFAULT_PREPROCESSOR, sublinear_tf=True)),
                ("clf", MultinomialNB(alpha=0.3)),
            ]
        ),
        texts,
        labels,
        n_splits=n_splits,
        random_state=seed,
    )
    fold_sizes = [
        (len(train_idx), len(validation_idx))
        for train_idx, validation_idx in stratified_kfold_indices(labels, n_splits, seed)
    ]

    variant_scores = _variant_scores(texts, labels, split_seed, n_splits)
    ngram_scores = _ngram_scores(texts, labels, split_seed, n_splits)

    # out-of-fold comparison for every model: on this corpus the random
    # hold-out saturates, so CV is what separates the candidates
    for name, factory in factories.items():
        model_oof, _ = out_of_fold_predictions(
            factory, texts, labels, n_splits=n_splits, random_state=seed
        )
        results[name]["out_of_fold"] = {
            "accuracy": _round(accuracy_score(labels, model_oof)),
            "macro_f1": _round(macro_f1_score(labels, model_oof, CLASSES)),
        }

    metrics = {
        "dataset": {
            "path": data_path.name,
            "sha256": _sha256(data_path),
            "rows_raw": len(raw_rows),
            "rows_clean": len(clean_rows),
            "class_counts_raw": audit.label_counts,
            "class_counts_clean": post_audit.label_counts,
            "label_distribution": label_distribution(labels),
        },
        "config": {
            "dataset_seed": dataset_seed,
            "split_seed": split_seed,
            "test_size": test_size,
            "train_rows": len(x_train),
            "test_rows": len(x_test),
            "classes": list(CLASSES),
            "preprocessing": {
                "lowercase": DEFAULT_PREPROCESSOR.lowercase,
                "strip_accents": DEFAULT_PREPROCESSOR.strip_accents,
                "replace_placeholders": DEFAULT_PREPROCESSOR.replace_placeholders,
                "keep_numbers": DEFAULT_PREPROCESSOR.keep_numbers,
                "remove_stopwords": DEFAULT_PREPROCESSOR.remove_stopwords,
                "lemmatize": DEFAULT_PREPROCESSOR.lemmatize,
                "stem": DEFAULT_PREPROCESSOR.stem,
                "min_token_len": DEFAULT_PREPROCESSOR.min_token_len,
            },
            "models": {
                "dummy_most_frequent": {"type": "DummyClassifier", "strategy": "most_frequent"},
                "bow_nb": {"vectorizer": "CountVectorizer(1,1)", "alpha": 1.0},
                "tfidf_nb": {"vectorizer": "TfidfVectorizer(sublinear_tf=True)", "alpha": 0.3},
                "tfidf_logreg": {"vectorizer": "TfidfVectorizer(sublinear_tf=True)", "epochs": 300},
            },
        },
        "cleaning": cleaning_log,
        "models": results,
        "cross_validation": {
            "folds": n_splits,
            "fold_sizes": fold_sizes,
            "accuracy_scores": [_round(score) for score in cv_scores],
            "mean_accuracy": _round(sum(cv_scores) / len(cv_scores)),
            "min_accuracy": _round(min(cv_scores)),
            "max_accuracy": _round(max(cv_scores)),
        },
        "preprocessing_variants_macro_f1": variant_scores,
        "ngram_variants": ngram_scores,
        "out_of_fold": oof_metrics,
        "ambiguous_holdout": {
            "rows": len(stress_texts),
            "accuracy": stress_block["accuracy"],
            "macro_f1": stress_block["macro_f1"],
            "per_class": stress_block["per_class"],
            "errors": [
                {
                    "text": error["text"],
                    "true_label": error["true_label"],
                    "predicted_label": error["predicted_label"],
                    "confidence": _round(error["confidence"], 3),
                }
                for error in stress_errors
            ],
        },
        "misclassified": {
            "source": "out_of_fold",
            "count": len(oof_errors),
            "inspected": len(oof_errors),
            "holdout_count": len(holdout_errors),
            "holdout_rows": len(x_test),
            "total_rows": len(texts),
        },
    }

    (reports_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    return metrics


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Day 14 ticket classifier baseline")
    parser.add_argument("--data", default=str(ROOT / "data" / "raw_tickets.csv"))
    parser.add_argument("--reports", default=str(ROOT / "reports"))
    parser.add_argument("--seed", type=int, default=42, help="CV seed")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--dataset-seed", type=int, default=7)
    args = parser.parse_args(argv)

    metrics = run(
        Path(args.data),
        Path(args.reports),
        seed=args.seed,
        split_seed=args.split_seed,
        test_size=args.test_size,
        n_splits=args.folds,
        dataset_seed=args.dataset_seed,
    )

    audit = audit_tickets(load_or_create_dataset(Path(args.data), seed=args.dataset_seed))
    print(audit.render())
    print()
    print("=" * 78)
    print("model comparison (hold-out set)")
    print("=" * 78)
    header = (
        f"{'model':<22}{'holdout_acc':>12}{'holdout_f1':>12}"
        f"{'oof_acc':>10}{'oof_f1':>9}"
    )
    print(header)
    print("-" * len(header))
    for name, block in metrics["models"].items():
        oof_block = block["out_of_fold"]
        print(
            f"{name:<22}{block['accuracy']:>12.3f}{block['macro_f1']:>12.3f}"
            f"{oof_block['accuracy']:>10.3f}{oof_block['macro_f1']:>9.3f}"
        )
    cv = metrics["cross_validation"]
    print(
        f"\n5-fold CV accuracy (tfidf_nb): mean={cv['mean_accuracy']:.3f} "
        f"min={cv['min_accuracy']:.3f} max={cv['max_accuracy']:.3f}"
    )
    print(f"preprocessing variants (macro-F1): {metrics['preprocessing_variants_macro_f1']}")
    print(
        "n-gram variants (macro-F1 / vocab): "
        + ", ".join(
            f"{name}={block['macro_f1']:.3f}/{block['vocabulary_size']}"
            for name, block in metrics["ngram_variants"].items()
        )
    )
    oof = metrics["out_of_fold"]
    print(
        f"out-of-fold (5-fold): accuracy={oof['accuracy']:.3f} macro_f1={oof['macro_f1']:.3f} "
        f"errors={metrics['misclassified']['count']} of {metrics['misclassified']['total_rows']}"
    )
    print(
        f"random hold-out errors: {metrics['misclassified']['holdout_count']} "
        f"of {metrics['misclassified']['holdout_rows']}"
    )
    stress = metrics["ambiguous_holdout"]
    print(
        f"ambiguous stress set: accuracy={stress['accuracy']:.3f} "
        f"macro_f1={stress['macro_f1']:.3f} "
        f"({len(stress['errors'])} of {stress['rows']} tickets misrouted)"
    )
    print(f"\nreports written to {Path(args.reports).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
