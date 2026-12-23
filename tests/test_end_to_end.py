"""End-to-end tests: dataset determinism, experiment run, artefacts, reproducibility."""

import json
import re

import pytest

import run_experiment
from nlp_baseline import (
    CLASSES,
    build_raw_dataset,
    read_csv,
    texts_and_labels,
    write_csv,
)

REQUIRED_ARTEFACTS = (
    "audit.txt",
    "audit.json",
    "classification_report.txt",
    "misclassified.md",
    "holdout_errors.md",
    "ambiguous_holdout.md",
    "top_features.md",
    "feature_vectors.md",
    "metrics.json",
)

TABLE_ROW = re.compile(r"^\| \d+ \|")


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    """Run the whole experiment once for the module."""
    workdir = tmp_path_factory.mktemp("experiment")
    metrics = run_experiment.run(
        data_path=workdir / "data" / "raw_tickets.csv",
        reports_dir=workdir / "reports",
    )
    return metrics, workdir


class TestDataset:
    def test_generation_is_deterministic(self):
        assert build_raw_dataset(seed=7) == build_raw_dataset(seed=7)

    def test_different_seed_gives_different_corpus(self):
        assert build_raw_dataset(seed=7) != build_raw_dataset(seed=8)

    def test_ticket_ids_are_unique_and_sequential(self, raw_rows):
        ids = [row["ticket_id"] for row in raw_rows]
        assert len(ids) == len(set(ids))
        assert ids == [f"T{index:04d}" for index in range(len(ids))]

    def test_rows_have_the_expected_columns(self, raw_rows):
        assert set(raw_rows[0]) == {"ticket_id", "description", "label"}

    def test_csv_round_trip(self, raw_rows, tmp_path):
        path = write_csv(raw_rows, tmp_path / "tickets.csv")
        assert read_csv(path) == raw_rows

    def test_load_or_create_writes_then_reuses_the_file(self, tmp_path):
        path = tmp_path / "data" / "raw_tickets.csv"
        assert not path.exists()
        first = run_experiment.load_or_create_dataset(path, seed=7)
        assert path.exists()
        second = run_experiment.load_or_create_dataset(path, seed=7)
        assert first == second

    def test_texts_and_labels_are_parallel(self, clean_rows):
        texts, labels = texts_and_labels(clean_rows)
        assert len(texts) == len(labels) == len(clean_rows)
        assert all(isinstance(text, str) for text in texts)


class TestExperimentResults:
    def test_baseline_meets_accuracy_threshold(self, experiment):
        metrics, _ = experiment
        assert metrics["models"]["tfidf_nb"]["accuracy"] >= 0.90

    def test_baseline_meets_macro_f1_threshold(self, experiment):
        metrics, _ = experiment
        assert metrics["models"]["tfidf_nb"]["macro_f1"] >= 0.85

    def test_model_clearly_beats_the_majority_class_floor(self, experiment):
        metrics, _ = experiment
        dummy = metrics["models"]["dummy_most_frequent"]
        baseline = metrics["models"]["tfidf_nb"]
        assert dummy["accuracy"] < 0.5
        assert baseline["accuracy"] - dummy["accuracy"] > 0.4
        assert baseline["macro_f1"] - dummy["macro_f1"] > 0.4

    def test_every_class_has_per_class_metrics(self, experiment):
        metrics, _ = experiment
        for block in metrics["models"].values():
            assert set(block["per_class"]) == set(CLASSES)
            for values in block["per_class"].values():
                assert 0.0 <= values["precision"] <= 1.0
                assert 0.0 <= values["recall"] <= 1.0
                assert 0.0 <= values["f1"] <= 1.0
                assert values["support"] >= 0

    def test_confusion_matrix_is_square_and_sums_to_test_rows(self, experiment):
        metrics, _ = experiment
        block = metrics["models"]["tfidf_nb"]["confusion_matrix"]
        matrix = block["matrix"]
        assert len(matrix) == len(block["labels"]) == len(CLASSES)
        assert all(len(row) == len(matrix) for row in matrix)
        assert sum(sum(row) for row in matrix) == metrics["config"]["test_rows"]

    def test_train_and_test_rows_cover_the_clean_dataset(self, experiment):
        metrics, _ = experiment
        assert (
            metrics["config"]["train_rows"] + metrics["config"]["test_rows"]
            == metrics["dataset"]["rows_clean"]
        )

    def test_cross_validation_has_one_score_per_fold(self, experiment):
        metrics, _ = experiment
        cv = metrics["cross_validation"]
        assert len(cv["accuracy_scores"]) == cv["folds"] == 5
        assert all(0.0 <= score <= 1.0 for score in cv["accuracy_scores"])
        assert cv["min_accuracy"] <= cv["mean_accuracy"] <= cv["max_accuracy"]

    def test_preprocessing_variants_are_all_reported(self, experiment):
        metrics, _ = experiment
        variants = metrics["preprocessing_variants_macro_f1"]
        assert set(variants) == {"raw", "stopwords+lemma", "stopwords+stem"}
        assert all(0.0 <= score <= 1.0 for score in variants.values())

    def test_ngram_variants_are_all_reported(self, experiment):
        metrics, _ = experiment
        ngrams = metrics["ngram_variants"]
        assert set(ngrams) == {"unigram", "unigram+bigram", "unigram+trigram"}
        for block in ngrams.values():
            assert 0.0 <= block["macro_f1"] <= 1.0
            assert block["vocabulary_size"] > 0
        # n-grams can only grow the vocabulary
        assert (
            ngrams["unigram"]["vocabulary_size"]
            < ngrams["unigram+bigram"]["vocabulary_size"]
            < ngrams["unigram+trigram"]["vocabulary_size"]
        )

    def test_misclassified_count_matches_the_error_list(self, experiment):
        metrics, workdir = experiment
        report = (workdir / "reports" / "misclassified.md").read_text(encoding="utf-8")
        rows = [line for line in report.splitlines() if TABLE_ROW.match(line)]
        assert len(rows) == metrics["misclassified"]["inspected"]
        assert metrics["misclassified"]["count"] >= 1  # there is always something to inspect
        assert metrics["misclassified"]["source"] == "out_of_fold"

    def test_out_of_fold_metrics_are_reported(self, experiment):
        metrics, _ = experiment
        oof = metrics["out_of_fold"]
        assert 0.0 < oof["accuracy"] <= 1.0
        assert 0.0 < oof["macro_f1"] <= 1.0
        assert set(oof["per_class"]) == set(CLASSES)
        # every ticket is scored exactly once out-of-fold
        assert sum(values["support"] for values in oof["per_class"].values()) == metrics[
            "dataset"
        ]["rows_clean"]

    def test_holdout_errors_artefact_is_consistent(self, experiment):
        metrics, workdir = experiment
        report = (workdir / "reports" / "holdout_errors.md").read_text(encoding="utf-8")
        rows = [line for line in report.splitlines() if TABLE_ROW.match(line)]
        assert len(rows) == metrics["misclassified"]["holdout_count"]
        assert metrics["misclassified"]["holdout_rows"] == metrics["config"]["test_rows"]

    def test_ambiguous_stress_set_is_actually_hard(self, experiment):
        metrics, workdir = experiment
        stress = metrics["ambiguous_holdout"]
        assert stress["rows"] == 12
        # a bag-of-words model must not ace a deliberately ambiguous set
        assert 0.0 < stress["accuracy"] < 1.0
        assert stress["errors"], "the stress set must expose at least one error"
        for error in stress["errors"]:
            assert error["true_label"] != error["predicted_label"]
        report = (workdir / "reports" / "ambiguous_holdout.md").read_text(encoding="utf-8")
        assert "Ambiguous stress set" in report
        assert "macro-F1" in report

    def test_dataset_fingerprint_is_recorded(self, experiment):
        metrics, _ = experiment
        assert len(metrics["dataset"]["sha256"]) == 64
        assert metrics["dataset"]["rows_raw"] == 299
        assert metrics["dataset"]["rows_clean"] == 283

    def test_cleaning_log_is_recorded(self, experiment):
        metrics, _ = experiment
        cleaning = metrics["cleaning"]
        assert cleaning["input_rows"] - cleaning["output_rows"] == (
            cleaning["dropped_missing_label"]
            + cleaning["dropped_empty"]
            + cleaning["dropped_short"]
            + cleaning["dropped_duplicate"]
            + cleaning["dropped_conflict"]
        )


class TestArtefacts:
    def test_all_artefacts_are_written(self, experiment):
        _, workdir = experiment
        for name in REQUIRED_ARTEFACTS:
            path = workdir / "reports" / name
            assert path.exists(), f"missing artefact {name}"
            assert path.stat().st_size > 0, f"empty artefact {name}"

    def test_metrics_json_is_valid_and_complete(self, experiment):
        _, workdir = experiment
        payload = json.loads((workdir / "reports" / "metrics.json").read_text(encoding="utf-8"))
        assert set(payload) >= {
            "dataset",
            "config",
            "cleaning",
            "models",
            "cross_validation",
            "out_of_fold",
            "preprocessing_variants_macro_f1",
            "ambiguous_holdout",
            "misclassified",
        }
        assert set(payload["models"]) == {
            "dummy_most_frequent",
            "bow_nb",
            "tfidf_nb",
            "tfidf_logreg",
        }

    def test_classification_report_lists_every_class(self, experiment):
        _, workdir = experiment
        report = (workdir / "reports" / "classification_report.txt").read_text(encoding="utf-8")
        for label in CLASSES:
            assert label in report
        assert "macro avg" in report and "weighted avg" in report

    def test_audit_artefacts_describe_the_raw_defects(self, experiment):
        _, workdir = experiment
        payload = json.loads((workdir / "reports" / "audit.json").read_text(encoding="utf-8"))
        assert payload["empty_descriptions"] == 3
        assert payload["conflicting_groups"]
        text = (workdir / "reports" / "audit.txt").read_text(encoding="utf-8")
        assert "Label audit" in text

    def test_feature_vector_inspection_shows_tokens_and_weights(self, experiment):
        _, workdir = experiment
        text = (workdir / "reports" / "feature_vectors.md").read_text(encoding="utf-8")
        assert "vocabulary size" in text
        assert "top weighted features" in text

    def test_top_features_cover_every_class(self, experiment):
        _, workdir = experiment
        text = (workdir / "reports" / "top_features.md").read_text(encoding="utf-8")
        for label in CLASSES:
            assert f"## {label}" in text


class TestReproducibility:
    def test_two_runs_produce_byte_identical_metrics(self, tmp_path, experiment):
        _, first_dir = experiment
        second_dir = tmp_path / "second_run"
        run_experiment.run(
            data_path=second_dir / "data" / "raw_tickets.csv",
            reports_dir=second_dir / "reports",
        )
        first = (first_dir / "reports" / "metrics.json").read_bytes()
        second = (second_dir / "reports" / "metrics.json").read_bytes()
        assert first == second

    def test_two_runs_produce_identical_results(self, tmp_path, experiment):
        metrics_a, _ = experiment
        second_dir = tmp_path / "third_run"
        metrics_b = run_experiment.run(
            data_path=second_dir / "data" / "raw_tickets.csv",
            reports_dir=second_dir / "reports",
        )
        assert metrics_a["models"] == metrics_b["models"]
        assert metrics_a["cross_validation"] == metrics_b["cross_validation"]
        assert metrics_a["out_of_fold"] == metrics_b["out_of_fold"]
        assert metrics_a["ambiguous_holdout"] == metrics_b["ambiguous_holdout"]

    def test_seed_is_recorded_in_the_config(self, experiment):
        metrics, _ = experiment
        assert metrics["config"]["split_seed"] == 42
        assert metrics["config"]["dataset_seed"] == 7
        assert metrics["config"]["test_size"] == 0.25
