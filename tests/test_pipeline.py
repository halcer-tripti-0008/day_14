"""Pipeline, splitting and cross-validation tests.

The leakage tests here are the executable form of acceptance criterion
"text preprocessing is fit only within the training workflow": the vocabulary
and the IDF weights must be identical to a vectorizer fitted on the training
rows alone, and must differ from one fitted on train+test.
"""

import math

import pytest

from nlp_baseline.models import DummyClassifier, MultinomialNB
from nlp_baseline.pipeline import (
    Pipeline,
    cross_val_score,
    out_of_fold_predictions,
    stratified_kfold_indices,
    train_test_split,
)
from nlp_baseline.vectorizers import CountVectorizer, TfidfVectorizer

TRAIN_DOCS = [
    "invoice payment failed twice",
    "refund not received invoice",
    "app crashes on upload",
    "app is slow and crashes",
    "password reset email missing",
    "cannot reset my password",
]
TRAIN_LABELS = ["billing", "billing", "technical", "technical", "account", "account"]
TEST_DOCS = [
    "parcel delivery is late again",
    "invoice payment failed twice",
]


def make_pipeline():
    return Pipeline(
        [
            ("vectorizer", TfidfVectorizer()),
            ("clf", MultinomialNB(alpha=0.3)),
        ]
    )


class TestPipelineBasics:
    def test_fit_predict_returns_one_label_per_row(self):
        pipeline = make_pipeline().fit(TRAIN_DOCS, TRAIN_LABELS)
        predictions = pipeline.predict(TRAIN_DOCS)
        assert len(predictions) == len(TRAIN_DOCS)
        assert set(predictions) <= set(TRAIN_LABELS)

    def test_classes_come_from_the_classifier(self):
        pipeline = make_pipeline().fit(TRAIN_DOCS, TRAIN_LABELS)
        assert pipeline.classes_ == sorted(set(TRAIN_LABELS))

    def test_predict_proba_aligns_with_classes(self):
        pipeline = make_pipeline().fit(TRAIN_DOCS, TRAIN_LABELS)
        probabilities = pipeline.predict_proba(TEST_DOCS)
        assert len(probabilities) == len(TEST_DOCS)
        assert all(len(row) == len(pipeline.classes_) for row in probabilities)
        for row in probabilities:
            assert sum(row) == pytest.approx(1.0)

    def test_predict_before_fit_raises(self):
        with pytest.raises(RuntimeError):
            make_pipeline().predict(TEST_DOCS)

    def test_score_matches_accuracy(self):
        pipeline = make_pipeline().fit(TRAIN_DOCS, TRAIN_LABELS)
        assert pipeline.score(TRAIN_DOCS, TRAIN_LABELS) == pytest.approx(1.0)

    def test_feature_names_come_from_the_last_transformer(self):
        pipeline = make_pipeline().fit(TRAIN_DOCS, TRAIN_LABELS)
        assert pipeline.get_feature_names_out() == pipeline.named_steps[
            "vectorizer"
        ].get_feature_names_out()

    def test_repr_lists_the_steps(self):
        assert "vectorizer" in repr(make_pipeline())
        assert "clf" in repr(make_pipeline())

    def test_duplicate_step_names_are_rejected(self):
        with pytest.raises(ValueError):
            Pipeline([("step", TfidfVectorizer()), ("step", MultinomialNB())])

    def test_empty_pipeline_is_rejected(self):
        with pytest.raises(ValueError):
            Pipeline([])

    def test_get_params_is_deep(self):
        params = make_pipeline().get_params()
        assert "clf__alpha" in params
        assert "vectorizer__ngram_range" in params

    def test_set_params_reaches_into_steps(self):
        pipeline = make_pipeline().set_params(clf__alpha=0.7, vectorizer__ngram_range=(1, 2))
        assert pipeline.named_steps["clf"].alpha == 0.7
        assert pipeline.named_steps["vectorizer"].ngram_range == (1, 2)

    def test_set_params_rejects_unknown_steps(self):
        with pytest.raises(ValueError):
            make_pipeline().set_params(nope__alpha=1)
        with pytest.raises(ValueError):
            make_pipeline().set_params(alpha=1)

    def test_works_with_a_count_vectorizer_and_dummy_classifier(self):
        pipeline = Pipeline(
            [("vectorizer", CountVectorizer()), ("clf", DummyClassifier())]
        ).fit(TRAIN_DOCS, TRAIN_LABELS)
        # every class has 2 training rows, so the tie is broken alphabetically
        assert set(pipeline.predict(TEST_DOCS)) == {"account"}


class TestNoLeakage:
    def test_vocabulary_ignores_terms_that_only_exist_in_test(self):
        pipeline = make_pipeline().fit(TRAIN_DOCS, TRAIN_LABELS)
        vectorizer = pipeline.named_steps["vectorizer"]
        assert "parcel" not in vectorizer.vocabulary_
        assert "delivery" not in vectorizer.vocabulary_

    def test_idf_equals_idf_fitted_on_training_rows_only(self):
        pipeline = make_pipeline().fit(TRAIN_DOCS, TRAIN_LABELS)
        pipeline_idf = pipeline.named_steps["vectorizer"].idf_by_term()

        reference = TfidfVectorizer().fit(TRAIN_DOCS).idf_by_term()
        assert pipeline_idf == pytest.approx(reference)

    def test_idf_differs_from_idf_computed_on_train_plus_test(self):
        pipeline = make_pipeline().fit(TRAIN_DOCS, TRAIN_LABELS)
        pipeline_idf = pipeline.named_steps["vectorizer"].idf_by_term()

        leaky = TfidfVectorizer().fit(TRAIN_DOCS + TEST_DOCS).idf_by_term()
        # "invoice" appears in 2 train rows but 3 rows overall -> idf must differ
        assert leaky["invoice"] != pytest.approx(pipeline_idf["invoice"])

    def test_idf_matches_manual_computation_on_training_rows(self):
        pipeline = make_pipeline().fit(TRAIN_DOCS, TRAIN_LABELS)
        vectorizer = pipeline.named_steps["vectorizer"]
        df = vectorizer.document_frequencies_["app"]
        expected = math.log((1 + len(TRAIN_DOCS)) / (1 + df)) + 1
        assert vectorizer.idf_by_term()["app"] == pytest.approx(expected)

    def test_classifier_sees_exactly_the_vectorizer_vocabulary(self):
        pipeline = make_pipeline().fit(TRAIN_DOCS, TRAIN_LABELS)
        vectorizer = pipeline.named_steps["vectorizer"]
        classifier = pipeline.named_steps["clf"]
        assert classifier.n_features_ == len(vectorizer.vocabulary_)
        assert len(classifier.feature_log_prob_[0]) == len(vectorizer.vocabulary_)

    def test_transform_does_not_refit_the_vectorizer(self):
        pipeline = make_pipeline().fit(TRAIN_DOCS, TRAIN_LABELS)
        vectorizer = pipeline.named_steps["vectorizer"]
        vocabulary_before = dict(vectorizer.vocabulary_)
        idf_before = list(vectorizer.idf_)
        pipeline.predict(TEST_DOCS)
        assert vectorizer.vocabulary_ == vocabulary_before
        assert vectorizer.idf_ == idf_before

    def test_unseen_document_becomes_an_all_zero_row(self):
        pipeline = make_pipeline().fit(TRAIN_DOCS, TRAIN_LABELS)
        rows = pipeline.transform(["completely unknown vocabulary here"])
        assert rows == [{}]

    def test_unseen_document_still_gets_a_prediction(self):
        pipeline = make_pipeline().fit(TRAIN_DOCS, TRAIN_LABELS)
        prediction = pipeline.predict(["completely unknown vocabulary here"])
        assert prediction[0] in pipeline.classes_


class TestTrainTestSplit:
    def test_sizes_and_disjointness(self):
        texts = [f"ticket number {index}" for index in range(100)]
        labels = ["billing" if index % 2 else "technical" for index in range(100)]
        x_train, x_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.25, random_state=42
        )
        # 50 rows per class * 0.25 = 12.5 -> rounded half-up to 13 per class
        assert len(x_test) == 26
        assert len(x_train) == 74
        assert set(x_train).isdisjoint(set(x_test))
        assert set(x_train) | set(x_test) == set(texts)
        assert len(y_train) == 74 and len(y_test) == 26

    def test_split_is_deterministic(self):
        texts = [f"ticket {index}" for index in range(60)]
        labels = ["billing"] * 40 + ["technical"] * 20
        first = train_test_split(texts, labels, random_state=7)
        second = train_test_split(texts, labels, random_state=7)
        assert first == second
        other = train_test_split(texts, labels, random_state=8)
        assert other != first

    def test_stratification_preserves_class_balance(self):
        texts = [f"ticket {index}" for index in range(100)]
        labels = ["billing"] * 70 + ["delivery"] * 30
        _, _, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=1, stratify=True
        )
        assert y_test.count("delivery") == 6
        assert y_test.count("billing") == 14
        assert y_train.count("delivery") == 24

    def test_singleton_class_stays_in_training(self):
        texts = [f"ticket {index}" for index in range(21)]
        labels = ["billing"] * 20 + ["rare"]
        x_train, x_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=0
        )
        assert "rare" in y_train
        assert "rare" not in y_test

    def test_non_stratified_split_keeps_sizes(self):
        texts = [f"ticket {index}" for index in range(50)]
        labels = ["billing"] * 50
        x_train, x_test, _, _ = train_test_split(
            texts, labels, test_size=0.3, random_state=0, stratify=False
        )
        assert len(x_train) == 35
        assert len(x_test) == 15

    def test_invalid_arguments_raise(self):
        with pytest.raises(ValueError):
            train_test_split(["a"], ["b", "c"])
        with pytest.raises(ValueError):
            train_test_split(["a", "b"], ["x", "y"], test_size=1.5)


class TestCrossValidation:
    def test_each_row_is_validated_exactly_once(self):
        labels = ["billing"] * 30 + ["technical"] * 20 + ["delivery"] * 10
        pairs = stratified_kfold_indices(labels, n_splits=5, random_state=0)
        assert len(pairs) == 5
        validated = [index for _, validation in pairs for index in validation]
        assert sorted(validated) == list(range(len(labels)))
        for train, validation in pairs:
            assert set(train).isdisjoint(validation)
            assert len(train) + len(validation) == len(labels)

    def test_folds_are_stratified(self):
        labels = ["billing"] * 30 + ["delivery"] * 10
        for _, validation in stratified_kfold_indices(labels, n_splits=5, random_state=0):
            assert sum(1 for index in validation if labels[index] == "delivery") == 2

    def test_invalid_fold_counts_raise(self):
        with pytest.raises(ValueError):
            stratified_kfold_indices(["a", "b"], n_splits=1)
        with pytest.raises(ValueError):
            stratified_kfold_indices(["a"], n_splits=5)

    def test_cross_val_score_returns_one_score_per_fold(self):
        texts = TRAIN_DOCS * 3
        labels = TRAIN_LABELS * 3
        scores = cross_val_score(make_pipeline, texts, labels, n_splits=3, random_state=0)
        assert len(scores) == 3
        assert all(0.0 <= score <= 1.0 for score in scores)

    def test_cross_val_score_builds_a_fresh_model_per_fold(self):
        created = []

        def factory():
            model = make_pipeline()
            created.append(model)
            return model

        cross_val_score(factory, TRAIN_DOCS, TRAIN_LABELS, n_splits=3, random_state=0)
        assert len(created) == 3
        assert len({id(model) for model in created}) == 3

    def test_cross_val_score_is_deterministic(self):
        first = cross_val_score(make_pipeline, TRAIN_DOCS, TRAIN_LABELS, n_splits=3, random_state=3)
        second = cross_val_score(make_pipeline, TRAIN_DOCS, TRAIN_LABELS, n_splits=3, random_state=3)
        assert first == second


class TestOutOfFoldPredictions:
    def test_matches_a_manual_fold_by_fold_implementation(self):
        texts, labels = TRAIN_DOCS, TRAIN_LABELS
        expected = [None] * len(texts)
        for train_idx, validation_idx in stratified_kfold_indices(labels, 3, 0):
            model = make_pipeline().fit([texts[i] for i in train_idx], [labels[i] for i in train_idx])
            fold_predictions = model.predict([texts[i] for i in validation_idx])
            for offset, index in enumerate(validation_idx):
                expected[index] = fold_predictions[offset]

        predictions, _ = out_of_fold_predictions(make_pipeline, texts, labels, n_splits=3, random_state=0)
        assert predictions == expected

    def test_every_row_gets_exactly_one_prediction(self):
        predictions, probabilities = out_of_fold_predictions(
            make_pipeline, TRAIN_DOCS, TRAIN_LABELS, n_splits=3, with_probabilities=True
        )
        assert len(predictions) == len(TRAIN_DOCS)
        assert all(prediction in set(TRAIN_LABELS) for prediction in predictions)
        assert len(probabilities) == len(TRAIN_DOCS)
        for row in probabilities:
            assert len(row) == len(set(TRAIN_LABELS))
            assert sum(row) == pytest.approx(1.0)

    def test_probabilities_are_omitted_by_default(self):
        _, probabilities = out_of_fold_predictions(
            make_pipeline, TRAIN_DOCS, TRAIN_LABELS, n_splits=3
        )
        assert probabilities == [None] * len(TRAIN_DOCS)

    def test_is_deterministic(self):
        first, _ = out_of_fold_predictions(make_pipeline, TRAIN_DOCS, TRAIN_LABELS, 3, 1)
        second, _ = out_of_fold_predictions(make_pipeline, TRAIN_DOCS, TRAIN_LABELS, 3, 1)
        assert first == second

    def test_uses_a_fresh_model_per_fold(self):
        created = []

        def factory():
            model = make_pipeline()
            created.append(model)
            return model

        out_of_fold_predictions(factory, TRAIN_DOCS, TRAIN_LABELS, n_splits=3)
        assert len(created) == 3
        assert len({id(model) for model in created}) == 3
