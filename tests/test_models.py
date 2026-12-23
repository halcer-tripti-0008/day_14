"""Tests for the classifiers (Naive Bayes, softmax regression, dummy floor)."""

import math

import pytest

from nlp_baseline.models import DummyClassifier, LogisticRegression, MultinomialNB

# feature indices 0..3, two clearly separable classes
SEPARABLE_X = [
    {0: 1.0, 1: 1.0},
    {0: 2.0, 1: 1.0},
    {2: 1.0},
    {2: 1.0, 3: 2.0},
]
SEPARABLE_Y = ["alpha", "alpha", "beta", "beta"]


class TestMultinomialNB:
    def test_separates_simple_data(self):
        model = MultinomialNB().fit(SEPARABLE_X, SEPARABLE_Y)
        assert model.predict(SEPARABLE_X) == SEPARABLE_Y
        assert model.score(SEPARABLE_X, SEPARABLE_Y) == 1.0

    def test_classes_are_sorted(self):
        model = MultinomialNB().fit(SEPARABLE_X, SEPARABLE_Y)
        assert model.classes_ == ["alpha", "beta"]

    def test_probabilities_sum_to_one(self):
        model = MultinomialNB().fit(SEPARABLE_X, SEPARABLE_Y)
        for row in model.predict_proba(SEPARABLE_X):
            assert sum(row) == pytest.approx(1.0)
            assert all(0.0 <= value <= 1.0 for value in row)

    def test_log_proba_matches_log_of_proba(self):
        model = MultinomialNB().fit(SEPARABLE_X, SEPARABLE_Y)
        proba = model.predict_proba(SEPARABLE_X)[0]
        log_proba = model.predict_log_proba(SEPARABLE_X)[0]
        assert log_proba == pytest.approx([math.log(value) for value in proba])

    def test_class_priors_reflect_class_imbalance(self):
        X = [{0: 1.0}, {0: 1.0}, {0: 1.0}, {1: 1.0}]
        y = ["major", "major", "major", "minor"]
        model = MultinomialNB().fit(X, y)
        assert model.class_log_prior_[0] == pytest.approx(math.log(0.75))
        assert model.class_log_prior_[1] == pytest.approx(math.log(0.25))

    def test_fit_prior_false_gives_uniform_priors(self):
        model = MultinomialNB(fit_prior=False).fit(SEPARABLE_X, SEPARABLE_Y)
        assert model.class_log_prior_ == pytest.approx([math.log(0.5), math.log(0.5)])

    def test_unseen_feature_is_handled_by_smoothing(self):
        X = [{0: 1.0}, {0: 2.0}]
        y = ["alpha", "beta"]
        model = MultinomialNB(alpha=1.0).fit(X, y)
        proba = model.predict_proba([{9: 1.0}])[0]
        assert sum(proba) == pytest.approx(1.0)
        assert all(value > 0.0 for value in proba)

    def test_alpha_zero_still_returns_finite_probabilities(self):
        X = [{0: 1.0}, {0: 2.0}]
        y = ["alpha", "beta"]
        model = MultinomialNB(alpha=0.0).fit(X, y)
        proba = model.predict_proba([{9: 1.0}])[0]
        assert sum(proba) == pytest.approx(1.0)

    def test_larger_alpha_flattens_the_distribution(self):
        sharp = MultinomialNB(alpha=0.01).fit(SEPARABLE_X, SEPARABLE_Y)
        flat = MultinomialNB(alpha=100.0).fit(SEPARABLE_X, SEPARABLE_Y)
        assert max(sharp.predict_proba(SEPARABLE_X)[0]) > max(flat.predict_proba(SEPARABLE_X)[0])

    def test_zero_valued_features_do_not_affect_prediction(self):
        model = MultinomialNB().fit(SEPARABLE_X, SEPARABLE_Y)
        sparse_row = {0: 1.0, 1: 1.0}
        padded_row = {0: 1.0, 1: 1.0, 2: 0.0, 3: 0.0}
        assert model.predict([sparse_row]) == model.predict([padded_row])

    def test_predict_before_fit_raises(self):
        with pytest.raises(RuntimeError):
            MultinomialNB().predict([{0: 1.0}])

    def test_fit_with_mismatched_lengths_raises(self):
        with pytest.raises(ValueError):
            MultinomialNB().fit([{0: 1.0}], ["a", "b"])

    def test_negative_alpha_raises(self):
        with pytest.raises(ValueError):
            MultinomialNB(alpha=-1.0)

    def test_get_params_and_set_params(self):
        model = MultinomialNB()
        assert model.get_params() == {"alpha": 1.0, "fit_prior": True}
        model.set_params(alpha=0.5)
        assert model.alpha == 0.5
        with pytest.raises(ValueError):
            model.set_params(nope=1)


class TestLogisticRegression:
    def test_learns_separable_data(self):
        model = LogisticRegression(learning_rate=5.0, epochs=200).fit(SEPARABLE_X, SEPARABLE_Y)
        assert model.predict(SEPARABLE_X) == SEPARABLE_Y

    def test_loss_decreases(self):
        model = LogisticRegression(learning_rate=5.0, epochs=50).fit(SEPARABLE_X, SEPARABLE_Y)
        assert model.loss_history_[-1] < model.loss_history_[0]
        assert len(model.loss_history_) == 50

    def test_probabilities_sum_to_one(self):
        model = LogisticRegression(learning_rate=5.0, epochs=50).fit(SEPARABLE_X, SEPARABLE_Y)
        for row in model.predict_proba(SEPARABLE_X):
            assert sum(row) == pytest.approx(1.0)

    def test_training_is_deterministic(self):
        first = LogisticRegression(learning_rate=5.0, epochs=30).fit(SEPARABLE_X, SEPARABLE_Y)
        second = LogisticRegression(learning_rate=5.0, epochs=30).fit(SEPARABLE_X, SEPARABLE_Y)
        assert first.predict_proba(SEPARABLE_X) == second.predict_proba(SEPARABLE_X)

    def test_invalid_hyperparameters_raise(self):
        with pytest.raises(ValueError):
            LogisticRegression(learning_rate=0)
        with pytest.raises(ValueError):
            LogisticRegression(epochs=0)

    def test_predict_before_fit_raises(self):
        with pytest.raises(RuntimeError):
            LogisticRegression().predict([{0: 1.0}])


class TestDummyClassifier:
    def test_predicts_the_majority_class(self):
        X = [{0: 1.0}] * 4
        y = ["major", "major", "major", "minor"]
        model = DummyClassifier().fit(X, y)
        assert model.predict(X) == ["major"] * 4
        assert model.majority_class_ == "major"

    def test_probabilities_are_the_class_priors(self):
        X = [{0: 1.0}] * 4
        y = ["major", "major", "major", "minor"]
        model = DummyClassifier().fit(X, y)
        assert model.predict_proba(X)[0] == pytest.approx([0.75, 0.25])
        assert sum(model.class_prior_) == pytest.approx(1.0)

    def test_unsupported_strategy_raises(self):
        with pytest.raises(ValueError):
            DummyClassifier(strategy="uniform")

    def test_predict_before_fit_raises(self):
        with pytest.raises(RuntimeError):
            DummyClassifier().predict([{0: 1.0}])
