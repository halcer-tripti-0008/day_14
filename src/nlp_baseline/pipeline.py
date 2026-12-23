"""Leakage-aware pipeline, stratified splitting and cross-validation.

Why a pipeline (viva question 3): the vectorizer *learns* state (vocabulary,
document frequencies, IDF weights).  If that state were fitted on all data and
then split, test documents would influence the feature space and the reported
score would be optimistic.  ``Pipeline.fit`` fits every step on the training
rows only and only ``transform``-s the evaluation rows, which makes leakage
structurally impossible rather than a matter of discipline.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

from .evaluation import accuracy_score


class Pipeline:
    """Minimal sklearn-style pipeline: transformers followed by one estimator."""

    def __init__(self, steps: Sequence[Tuple[str, object]]) -> None:
        steps = list(steps)
        if not steps:
            raise ValueError("a pipeline needs at least one step")
        names = [name for name, _ in steps]
        if len(set(names)) != len(names):
            raise ValueError("pipeline step names must be unique")
        self.steps = steps
        self.named_steps: Dict[str, object] = dict(steps)

    # ------------------------------------------------------------------ helpers
    @property
    def _transformers(self):
        return self.steps[:-1]

    @property
    def _final(self):
        return self.steps[-1][1]

    def _transform_all(self, X):
        for _, step in self._transformers:
            X = step.transform(X)
        return X

    # --------------------------------------------------------------------- API
    def fit(self, X, y=None) -> "Pipeline":
        Xt = X
        for name, step in self._transformers:
            if hasattr(step, "fit_transform"):
                Xt = step.fit_transform(Xt, y)
            else:
                step.fit(Xt, y)
                Xt = step.transform(Xt)
            self.named_steps[name] = step
        self._final.fit(Xt, y)
        self.classes_ = getattr(self._final, "classes_", [])
        return self

    def transform(self, X):
        self._check_fitted()
        return self._transform_all(X)

    def predict(self, X):
        self._check_fitted()
        return self._final.predict(self._transform_all(X))

    def predict_proba(self, X):
        self._check_fitted()
        if not hasattr(self._final, "predict_proba"):
            raise AttributeError(f"{type(self._final).__name__} has no predict_proba")
        return self._final.predict_proba(self._transform_all(X))

    def score(self, X, y) -> float:
        return accuracy_score(list(y), self.predict(X))

    def _check_fitted(self) -> None:
        if not hasattr(self, "classes_"):
            raise RuntimeError("pipeline is not fitted yet - call fit() first")

    def get_feature_names_out(self) -> List[str]:
        """Feature names of the last transformer (for inspection/interpretation)."""
        self._check_fitted()
        transformers = [step for _, step in self._transformers]
        if not transformers:
            raise AttributeError("pipeline has no transformer to name features from")
        return transformers[-1].get_feature_names_out()

    def get_params(self, deep: bool = True) -> Dict[str, object]:
        params: Dict[str, object] = {"steps": self.steps}
        if deep:
            for name, step in self.steps:
                if hasattr(step, "get_params"):
                    for key, value in step.get_params().items():
                        params[f"{name}__{key}"] = value
        return params

    def set_params(self, **params) -> "Pipeline":
        for key, value in params.items():
            if key == "steps":
                self.steps = list(value)
                self.named_steps = dict(self.steps)
                continue
            if "__" not in key:
                raise ValueError(f"unknown pipeline parameter {key!r}")
            name, inner = key.split("__", 1)
            if name not in self.named_steps:
                raise ValueError(f"unknown pipeline step {name!r}")
            self.named_steps[name].set_params(**{inner: value})
        return self

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        inner = " -> ".join(f"{name}({type(step).__name__})" for name, step in self.steps)
        return f"Pipeline[{inner}]"


def _round_half_up(value: float) -> int:
    """Round .5 upwards (Python's ``round`` is banker's rounding: 12.5 -> 12)."""
    return int(math.floor(value + 0.5))


def train_test_split(
    X: Sequence,
    y: Sequence,
    test_size: float = 0.25,
    random_state: int = 42,
    stratify: bool = True,
) -> Tuple[List, List, List, List]:
    """Deterministic train/test split, stratified by label by default.

    Returns ``(X_train, X_test, y_train, y_test)``.  Stratification keeps the
    rare classes (delivery, account) represented in the test set; without it a
    10% class can vanish from a 25% hold-out and macro-F1 becomes meaningless.
    """
    if len(X) != len(y):
        raise ValueError("X and y have inconsistent lengths")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be in (0, 1)")

    rng = random.Random(random_state)
    n_rows = len(X)

    if not stratify:
        indices = list(range(n_rows))
        rng.shuffle(indices)
        n_test = max(1, _round_half_up(n_rows * test_size))
        test_idx, train_idx = indices[:n_test], indices[n_test:]
    else:
        by_label: Dict[object, List[int]] = {}
        for index, label in enumerate(y):
            by_label.setdefault(label, []).append(index)
        train_idx, test_idx = [], []
        for label in sorted(by_label, key=str):
            group = list(by_label[label])
            rng.shuffle(group)
            if len(group) == 1:
                train_idx.extend(group)  # a single example must stay in train
                continue
            # half-up rounding per class, so every class keeps its proportion
            n_test = max(1, _round_half_up(len(group) * test_size))
            n_test = min(n_test, len(group) - 1)
            test_idx.extend(group[:n_test])
            train_idx.extend(group[n_test:])
        rng.shuffle(train_idx)
        rng.shuffle(test_idx)

    return (
        [X[i] for i in train_idx],
        [X[i] for i in test_idx],
        [y[i] for i in train_idx],
        [y[i] for i in test_idx],
    )


def stratified_kfold_indices(
    y: Sequence,
    n_splits: int = 5,
    random_state: int = 0,
) -> List[Tuple[List[int], List[int]]]:
    """Stratified k-fold index pairs ``(train_indices, validation_indices)``."""
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    n_rows = len(y)
    if n_splits > n_rows:
        raise ValueError("n_splits cannot exceed the number of rows")

    rng = random.Random(random_state)
    by_label: Dict[object, List[int]] = {}
    for index, label in enumerate(y):
        by_label.setdefault(label, []).append(index)

    folds: List[List[int]] = [[] for _ in range(n_splits)]
    # A single running cursor (not a per-class restart) keeps every fold
    # populated even when a class has fewer examples than there are folds,
    # while still distributing each class evenly across the folds.
    cursor = 0
    for label in sorted(by_label, key=str):
        group = list(by_label[label])
        rng.shuffle(group)
        for index in group:
            folds[cursor % n_splits].append(index)
            cursor += 1

    pairs = []
    for fold in range(n_splits):
        validation = sorted(folds[fold])
        validation_set = set(validation)
        train = [index for index in range(n_rows) if index not in validation_set]
        pairs.append((train, validation))
    return pairs


def cross_val_score(
    estimator_factory,
    X: Sequence,
    y: Sequence,
    n_splits: int = 5,
    random_state: int = 0,
    scoring=None,
) -> List[float]:
    """Run stratified k-fold CV; ``estimator_factory`` must return a fresh model.

    A factory (not a fitted estimator) is required so that every fold gets a new
    vectorizer whose vocabulary is fitted on that fold's training rows only.
    """
    if scoring is None:
        scoring = accuracy_score
    scores = []
    for train_idx, validation_idx in stratified_kfold_indices(y, n_splits, random_state):
        model = estimator_factory()
        model.fit([X[i] for i in train_idx], [y[i] for i in train_idx])
        predictions = model.predict([X[i] for i in validation_idx])
        scores.append(scoring([y[i] for i in validation_idx], predictions))
    return scores


def out_of_fold_predictions(
    estimator_factory,
    X: Sequence,
    y: Sequence,
    n_splits: int = 5,
    random_state: int = 0,
    with_probabilities: bool = False,
) -> Tuple[List, List]:
    """Predict every row with a model that never saw it (cross_val_predict).

    This is the honest source of error analysis: on a small, template-generated
    corpus the single hold-out can be perfect by luck, while the out-of-fold
    errors show what the model still gets wrong in-distribution.
    """
    predictions: List = [None] * len(X)
    probabilities: List = [None] * len(X)

    for train_idx, validation_idx in stratified_kfold_indices(y, n_splits, random_state):
        model = estimator_factory()
        model.fit([X[i] for i in train_idx], [y[i] for i in train_idx])
        fold_predictions = model.predict([X[i] for i in validation_idx])
        fold_probabilities = (
            model.predict_proba([X[i] for i in validation_idx]) if with_probabilities else None
        )
        for offset, index in enumerate(validation_idx):
            predictions[index] = fold_predictions[offset]
            if fold_probabilities is not None:
                probabilities[index] = fold_probabilities[offset]

    return predictions, probabilities
