"""Classifiers: Multinomial Naive Bayes, softmax regression, and a dummy floor.

All three consume the sparse ``list[dict[int, float]]`` rows produced by the
vectorizers, so they can be dropped into ``Pipeline`` interchangeably.

Metric-relevant choice: the dataset is imbalanced (billing tickets dominate), so
``predict`` is plain argmax but the evaluation module reports per-class and
macro-averaged scores, not accuracy alone.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SparseRow = Dict[int, float]


def _rows(X: Iterable) -> List[SparseRow]:
    return list(X)


class _BaseClassifier:
    classes_: List[str] = []

    def _check_fitted(self) -> None:
        if not getattr(self, "classes_", None):
            raise RuntimeError(f"{type(self).__name__} is not fitted yet - call fit() first")

    def fit(self, X, y):  # pragma: no cover - overridden
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    def score(self, X, y) -> float:
        predictions = self.predict(X)
        y = list(y)
        if len(predictions) != len(y):
            raise ValueError("X and y have inconsistent lengths")
        return sum(1 for p, t in zip(predictions, y) if p == t) / len(y)

    def get_params(self) -> Dict[str, object]:
        return dict(self._params)

    def set_params(self, **params):
        for key, value in params.items():
            if key not in self._params:
                raise ValueError(f"unknown parameter {key!r}")
            self._params[key] = value
            setattr(self, key, value)
        return self


class MultinomialNB(_BaseClassifier):
    """Multinomial Naive Bayes with Laplace/Lidstone smoothing.

    ``alpha=1.0`` is Laplace smoothing; it keeps unseen features from producing
    a zero probability and, because it is applied per class, it also stops a
    class with few examples from being over-confident.
    """

    def __init__(self, alpha: float = 1.0, fit_prior: bool = True) -> None:
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        self.alpha = alpha
        self.fit_prior = fit_prior
        self._params = {"alpha": alpha, "fit_prior": fit_prior}
        self.classes_ = []
        self.class_log_prior_: List[float] = []
        self.feature_log_prob_: List[List[float]] = []
        self.n_features_: int = 0

    def fit(self, X, y) -> "MultinomialNB":
        rows, labels = _rows(X), list(y)
        if len(rows) != len(labels):
            raise ValueError("X and y have inconsistent lengths")
        if not rows:
            raise ValueError("cannot fit on zero rows")

        self.classes_ = sorted(set(labels))
        index_of = {label: i for i, label in enumerate(self.classes_)}
        n_classes = len(self.classes_)

        class_counts = [0] * n_classes
        feature_totals = [0.0] * n_classes
        sparse_counts: List[Dict[int, float]] = [dict() for _ in range(n_classes)]
        n_features = 0

        for row, label in zip(rows, labels):
            k = index_of[label]
            class_counts[k] += 1
            bucket = sparse_counts[k]
            for feature, value in row.items():
                if value == 0:
                    continue
                bucket[feature] = bucket.get(feature, 0.0) + value
                feature_totals[k] += value
                if feature + 1 > n_features:
                    n_features = feature + 1

        n_features = max(n_features, 1)
        self.n_features_ = n_features
        total_documents = len(rows)

        if self.fit_prior:
            self.class_log_prior_ = [
                math.log(count / total_documents) if count else float("-inf")
                for count in class_counts
            ]
        else:
            self.class_log_prior_ = [math.log(1.0 / n_classes)] * n_classes

        denominator = [feature_totals[k] + self.alpha * n_features for k in range(n_classes)]
        feature_log_prob: List[List[float]] = []
        for k in range(n_classes):
            bucket = sparse_counts[k]
            log_prob = [0.0] * n_features
            denom = denominator[k]
            for feature in range(n_features):
                numerator = bucket.get(feature, 0.0) + self.alpha
                # alpha=0 makes an unseen feature impossible for this class; keep
                # it finite so predict_proba never raises or returns NaN.
                log_prob[feature] = (
                    math.log(max(numerator, 1e-12)) - math.log(denom) if denom > 0 else 0.0
                )
            feature_log_prob.append(log_prob)
        self.feature_log_prob_ = feature_log_prob
        self.class_counts_ = class_counts
        return self

    def _joint_log_likelihood(self, row: SparseRow) -> List[float]:
        scores = list(self.class_log_prior_)
        for k, log_prob in enumerate(self.feature_log_prob_):
            total = scores[k]
            for feature, value in row.items():
                if feature < len(log_prob):
                    total += value * log_prob[feature]
            scores[k] = total
        return scores

    def predict_log_proba(self, X) -> List[List[float]]:
        self._check_fitted()
        return [self._log_softmax(self._joint_log_likelihood(row)) for row in _rows(X)]

    @staticmethod
    def _log_softmax(scores: Sequence[float]) -> List[float]:
        maximum = max(scores)
        shifted = [score - maximum for score in scores]
        log_sum = math.log(sum(math.exp(value) for value in shifted))
        return [value - log_sum for value in shifted]

    def predict_proba(self, X) -> List[List[float]]:
        return [[math.exp(value) for value in row] for row in self.predict_log_proba(X)]

    def predict(self, X) -> List[str]:
        self._check_fitted()
        predictions = []
        for row in _rows(X):
            scores = self._joint_log_likelihood(row)
            best = max(range(len(scores)), key=lambda k: (scores[k], -k))
            predictions.append(self.classes_[best])
        return predictions

    def top_features(self, n: int = 10) -> Dict[str, List[Tuple[str, float]]]:
        """Most indicative feature indices per class (needs feature names from the vectorizer)."""
        result: Dict[str, List[Tuple[int, float]]] = {}
        for k, label in enumerate(self.classes_):
            ranked = sorted(
                enumerate(self.feature_log_prob_[k]), key=lambda item: (-item[1], item[0])
            )
            result[label] = ranked[:n]
        return result


class LogisticRegression(_BaseClassifier):
    """Multinomial logistic regression trained with sparse full-batch GD.

    Included because it gives better-calibrated probabilities than NB for error
    analysis (which is where NB's independence assumption usually hurts), and
    it is a second, independent sanity check on the pipeline.
    """

    def __init__(
        self,
        learning_rate: float = 2.0,
        epochs: int = 150,
        l2: float = 1e-4,
        random_state: int = 0,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.random_state = random_state  # GD is deterministic; kept for parity
        self._params = {
            "learning_rate": learning_rate,
            "epochs": epochs,
            "l2": l2,
            "random_state": random_state,
        }
        self.classes_ = []
        self.weights_: List[Dict[int, float]] = []
        self.biases_: List[float] = []
        self.loss_history_: List[float] = []

    def fit(self, X, y) -> "LogisticRegression":
        rows, labels = _rows(X), list(y)
        if len(rows) != len(labels):
            raise ValueError("X and y have inconsistent lengths")
        if not rows:
            raise ValueError("cannot fit on zero rows")

        self.classes_ = sorted(set(labels))
        index_of = {label: i for i, label in enumerate(self.classes_)}
        n_classes = len(self.classes_)
        n_features = max((max(row) + 1 for row in rows if row), default=1)

        weights: List[Dict[int, float]] = [dict() for _ in range(n_classes)]
        biases = [0.0] * n_classes
        n_rows = len(rows)
        loss_history: List[float] = []

        for epoch in range(self.epochs):
            grad_w: List[Dict[int, float]] = [dict() for _ in range(n_classes)]
            grad_b = [0.0] * n_classes
            loss = 0.0

            for row, label in zip(rows, labels):
                scores = [biases[k] + sum(weights[k].get(f, 0.0) * v for f, v in row.items())
                          for k in range(n_classes)]
                maximum = max(scores)
                exp_scores = [math.exp(score - maximum) for score in scores]
                total = sum(exp_scores)
                probs = [value / total for value in exp_scores]
                target = index_of[label]
                loss -= math.log(max(probs[target], 1e-15))
                for k in range(n_classes):
                    error = probs[k] - (1.0 if k == target else 0.0)
                    if error == 0.0:
                        continue
                    grad_b[k] += error
                    bucket = grad_w[k]
                    for feature, value in row.items():
                        bucket[feature] = bucket.get(feature, 0.0) + error * value

            loss_history.append(loss / n_rows)
            lr = self.learning_rate / (1.0 + 0.01 * epoch)
            for k in range(n_classes):
                biases[k] -= lr * grad_b[k] / n_rows
                for feature, gradient in grad_w[k].items():
                    current = weights[k].get(feature, 0.0)
                    weights[k][feature] = current - lr * (gradient / n_rows + self.l2 * current)

        self.weights_ = weights
        self.biases_ = biases
        self.loss_history_ = loss_history
        self.n_features_ = n_features
        return self

    def decision_function(self, X) -> List[List[float]]:
        self._check_fitted()
        scores = []
        for row in _rows(X):
            scores.append(
                [
                    self.biases_[k] + sum(self.weights_[k].get(f, 0.0) * v for f, v in row.items())
                    for k in range(len(self.classes_))
                ]
            )
        return scores

    def predict_proba(self, X) -> List[List[float]]:
        probabilities = []
        for scores in self.decision_function(X):
            maximum = max(scores)
            exp_scores = [math.exp(score - maximum) for score in scores]
            total = sum(exp_scores)
            probabilities.append([value / total for value in exp_scores])
        return probabilities

    def predict(self, X) -> List[str]:
        probabilities = self.predict_proba(X)
        predictions = []
        for row in probabilities:
            best = max(range(len(row)), key=lambda k: (row[k], -k))
            predictions.append(self.classes_[best])
        return predictions


class DummyClassifier(_BaseClassifier):
    """Baseline floor: always predicts the majority class (or the prior).

    Reporting this next to the real model makes the value of the classifier
    explicit, which matters more than usual on an imbalanced label set.
    """

    def __init__(self, strategy: str = "most_frequent") -> None:
        if strategy != "most_frequent":
            raise ValueError("only strategy='most_frequent' is supported")
        self.strategy = strategy
        self._params = {"strategy": strategy}
        self.classes_ = []
        self.class_prior_: List[float] = []
        self.majority_class_: Optional[str] = None

    def fit(self, X, y) -> "DummyClassifier":
        rows, labels = _rows(X), list(y)
        if len(rows) != len(labels):
            raise ValueError("X and y have inconsistent lengths")
        if not labels:
            raise ValueError("cannot fit on zero rows")
        self.classes_ = sorted(set(labels))
        counts = {label: labels.count(label) for label in self.classes_}
        total = len(labels)
        self.class_prior_ = [counts[label] / total for label in self.classes_]
        # ties are broken by label order, so the baseline is deterministic
        self.majority_class_ = sorted(self.classes_, key=lambda label: (-counts[label], label))[0]
        return self

    def predict(self, X) -> List[str]:
        self._check_fitted()
        return [self.majority_class_] * len(_rows(X))

    def predict_proba(self, X) -> List[List[float]]:
        self._check_fitted()
        return [list(self.class_prior_) for _ in _rows(X)]
