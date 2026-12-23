"""Tests for metrics and error-analysis helpers."""

import json

import pytest

from nlp_baseline.evaluation import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    label_distribution,
    macro_f1_score,
    macro_precision_score,
    macro_recall_score,
    misclassified_examples,
    per_class_metrics,
    top_features_per_class,
    weighted_f1_score,
)
from nlp_baseline.models import MultinomialNB
from nlp_baseline.pipeline import Pipeline
from nlp_baseline.vectorizers import CountVectorizer

Y_TRUE = ["a", "a", "a", "b", "b", "c"]
Y_PRED = ["a", "a", "b", "b", "c", "c"]


class TestAccuracy:
    def test_basic_accuracy(self):
        assert accuracy_score(Y_TRUE, Y_PRED) == pytest.approx(4 / 6)

    def test_perfect_predictions(self):
        assert accuracy_score(Y_TRUE, Y_TRUE) == 1.0

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            accuracy_score(["a"], ["a", "b"])

    def test_empty_input_raises(self):
        with pytest.raises(ValueError):
            accuracy_score([], [])


class TestPerClassMetrics:
    def test_hand_computed_values(self):
        metrics = per_class_metrics(Y_TRUE, Y_PRED)
        assert metrics["a"]["precision"] == pytest.approx(1.0)
        assert metrics["a"]["recall"] == pytest.approx(2 / 3)
        assert metrics["a"]["f1"] == pytest.approx(0.8)
        assert metrics["a"]["support"] == 3

        assert metrics["b"]["precision"] == pytest.approx(0.5)
        assert metrics["b"]["recall"] == pytest.approx(0.5)
        assert metrics["b"]["f1"] == pytest.approx(0.5)

        assert metrics["c"]["precision"] == pytest.approx(0.5)
        assert metrics["c"]["recall"] == pytest.approx(1.0)
        assert metrics["c"]["f1"] == pytest.approx(2 / 3)

    def test_confusion_counts_are_exposed(self):
        metrics = per_class_metrics(Y_TRUE, Y_PRED)
        assert metrics["a"]["true_positives"] == 2
        assert metrics["b"]["false_positives"] == 1
        assert metrics["c"]["false_negatives"] == 0

    def test_class_that_is_never_predicted_scores_zero_without_crashing(self):
        metrics = per_class_metrics(["a", "b"], ["a", "a"])
        assert metrics["b"]["precision"] == 0.0
        assert metrics["b"]["recall"] == 0.0
        assert metrics["b"]["f1"] == 0.0

    def test_explicit_label_subset(self):
        metrics = per_class_metrics(Y_TRUE, Y_PRED, labels=["a", "b"])
        assert set(metrics) == {"a", "b"}


class TestAverages:
    def test_macro_averages(self):
        assert macro_precision_score(Y_TRUE, Y_PRED) == pytest.approx((1.0 + 0.5 + 0.5) / 3)
        assert macro_recall_score(Y_TRUE, Y_PRED) == pytest.approx((2 / 3 + 0.5 + 1.0) / 3)
        assert macro_f1_score(Y_TRUE, Y_PRED) == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)

    def test_weighted_f1_weights_by_support(self):
        expected = (0.8 * 3 + 0.5 * 2 + (2 / 3) * 1) / 6
        assert weighted_f1_score(Y_TRUE, Y_PRED) == pytest.approx(expected)

    def test_macro_and_weighted_differ_on_imbalanced_data(self):
        y_true = ["major"] * 90 + ["minor"] * 10
        y_pred = ["major"] * 100  # minority never predicted
        major_f1 = 2 * 0.9 * 1.0 / (0.9 + 1.0)
        assert accuracy_score(y_true, y_pred) == pytest.approx(0.9)
        # accuracy 0.90 looks great, but macro-F1 exposes the dead minority class
        assert macro_f1_score(y_true, y_pred) == pytest.approx(major_f1 / 2)
        assert weighted_f1_score(y_true, y_pred) == pytest.approx(major_f1 * 0.9)
        assert macro_f1_score(y_true, y_pred) < weighted_f1_score(y_true, y_pred) < 0.9

    def test_perfect_predictions_give_perfect_averages(self):
        assert macro_f1_score(Y_TRUE, Y_TRUE) == 1.0
        assert weighted_f1_score(Y_TRUE, Y_TRUE) == 1.0


class TestConfusionMatrix:
    def test_orientation_is_true_by_predicted(self):
        labels, matrix = confusion_matrix(Y_TRUE, Y_PRED)
        assert labels == ["a", "b", "c"]
        assert matrix == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]

    def test_row_sums_equal_support(self):
        labels, matrix = confusion_matrix(Y_TRUE, Y_PRED)
        metrics = per_class_metrics(Y_TRUE, Y_PRED, labels)
        for index, label in enumerate(labels):
            assert sum(matrix[index]) == metrics[label]["support"]

    def test_label_order_can_be_forced(self):
        labels, matrix = confusion_matrix(Y_TRUE, Y_PRED, labels=["c", "a"])
        assert labels == ["c", "a"]
        assert matrix == [[1, 0], [0, 2]]


class TestClassificationReport:
    def test_report_contains_all_sections(self):
        report = classification_report(Y_TRUE, Y_PRED)
        assert "precision" in report and "recall" in report and "f1" in report
        assert "support" in report
        assert "accuracy" in report
        assert "macro avg" in report
        assert "weighted avg" in report
        for label in ("a", "b", "c"):
            assert label in report

    def test_report_numbers_are_rounded(self):
        report = classification_report(Y_TRUE, Y_PRED, digits=2)
        assert "0.67" in report
        assert "0.667" not in report

    def test_report_can_be_json_serialised_alongside_metrics(self):
        payload = {"report": classification_report(Y_TRUE, Y_PRED)}
        assert json.loads(json.dumps(payload))["report"] == payload["report"]


class TestMisclassifiedExamples:
    def setup_method(self):
        self.texts = ["t1", "t2", "t3", "t4"]
        self.y_true = ["billing", "technical", "billing", "delivery"]
        self.y_pred = ["billing", "billing", "account", "delivery"]
        self.classes = ["account", "billing", "delivery", "technical"]
        self.probabilities = [
            [0.05, 0.90, 0.03, 0.02],  # correct
            [0.10, 0.80, 0.05, 0.05],  # wrong, 0.80 confident
            [0.55, 0.40, 0.03, 0.02],  # wrong, 0.55 confident
            [0.01, 0.01, 0.97, 0.01],  # correct
        ]

    def test_only_errors_are_returned(self):
        errors = misclassified_examples(
            self.texts,
            self.y_true,
            self.y_pred,
            probabilities=self.probabilities,
            classes=self.classes,
        )
        assert [error["index"] for error in errors] == [1, 2]

    def test_sorted_by_confidence_descending(self):
        errors = misclassified_examples(
            self.texts,
            self.y_true,
            self.y_pred,
            probabilities=self.probabilities,
            classes=self.classes,
        )
        confidences = [error["confidence"] for error in errors]
        assert confidences == sorted(confidences, reverse=True)
        assert confidences[0] == pytest.approx(0.80)

    def test_payload_contains_labels_and_probability_map(self):
        error = misclassified_examples(
            self.texts,
            self.y_true,
            self.y_pred,
            probabilities=self.probabilities,
            classes=self.classes,
        )[0]
        assert error["text"] == "t2"
        assert error["true_label"] == "technical"
        assert error["predicted_label"] == "billing"
        assert error["probabilities"]["billing"] == pytest.approx(0.80)

    def test_max_examples_caps_the_output(self):
        errors = misclassified_examples(
            self.texts, self.y_true, self.y_pred, max_examples=1
        )
        assert len(errors) == 1

    def test_min_confidence_filters_low_confidence_errors(self):
        errors = misclassified_examples(
            self.texts,
            self.y_true,
            self.y_pred,
            probabilities=self.probabilities,
            classes=self.classes,
            min_confidence=0.6,
        )
        assert [error["index"] for error in errors] == [1]

    def test_works_without_probabilities(self):
        errors = misclassified_examples(self.texts, self.y_true, self.y_pred)
        assert len(errors) == 2
        assert errors[0]["confidence"] == 0.0

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            misclassified_examples(["t"], ["a"], [])


class TestTopFeatures:
    def test_returns_ranked_feature_names_per_class(self):
        docs = ["invoice payment refund", "invoice charged twice", "app crash upload", "app error crash"]
        labels = ["billing", "billing", "technical", "technical"]
        pipeline = Pipeline(
            [("vectorizer", CountVectorizer()), ("clf", MultinomialNB())]
        ).fit(docs, labels)

        importance = top_features_per_class(pipeline, n=3)
        assert set(importance) == {"billing", "technical"}
        for features in importance.values():
            assert len(features) == 3
            assert all(isinstance(name, str) for name, _ in features)
            weights = [weight for _, weight in features]
            assert weights == sorted(weights, reverse=True)
        assert importance["billing"][0][0] in {"invoice", "payment", "refund", "charged", "twice"}
        assert importance["technical"][0][0] in {"app", "crash", "upload", "error"}

    def test_unsupported_estimator_raises(self):
        from nlp_baseline.models import DummyClassifier

        pipeline = Pipeline(
            [("vectorizer", CountVectorizer()), ("clf", DummyClassifier())]
        ).fit(["invoice wrong", "app crash"], ["billing", "technical"])
        with pytest.raises(TypeError):
            top_features_per_class(pipeline)


class TestLabelDistribution:
    def test_sorted_by_descending_count(self):
        assert label_distribution(["b", "a", "a", "c", "a", "b"]) == {
            "a": 3,
            "b": 2,
            "c": 1,
        }

    def test_empty_input(self):
        assert label_distribution([]) == {}
