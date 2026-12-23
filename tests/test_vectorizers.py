"""Tests for the sparse Bag-of-Words and TF-IDF vectorizers."""

import math

import pytest

from nlp_baseline.preprocessing import Preprocessor
from nlp_baseline.vectorizers import CountVectorizer, TfidfVectorizer

DOCS = [
    "the app crashes on upload",
    "the app is slow",
    "billing invoice wrong",
]


def names(vectorizer):
    return vectorizer.get_feature_names_out()


class TestCountVectorizer:
    def test_vocabulary_is_sorted_and_contiguous(self):
        vectorizer = CountVectorizer().fit(DOCS)
        assert names(vectorizer) == sorted(names(vectorizer))
        assert sorted(vectorizer.vocabulary_.values()) == list(range(len(vectorizer.vocabulary_)))
        assert names(vectorizer) == ["app", "billing", "crashes", "invoice", "slow", "upload", "wrong"]

    def test_transform_produces_bag_of_words_counts(self):
        vectorizer = CountVectorizer().fit(DOCS)
        row = vectorizer.transform([DOCS[0]])[0]
        index = vectorizer.vocabulary_
        assert row == {index["app"]: 1.0, index["crashes"]: 1.0, index["upload"]: 1.0}

    def test_repeated_term_is_counted(self):
        vectorizer = CountVectorizer(preprocessor=Preprocessor(remove_stopwords=False))
        row = vectorizer.fit_transform(["invoice invoice wrong"])[0]
        assert row[vectorizer.vocabulary_["invoice"]] == 2.0

    def test_binary_mode_collapses_counts(self):
        vectorizer = CountVectorizer(
            binary=True, preprocessor=Preprocessor(remove_stopwords=False)
        )
        row = vectorizer.fit_transform(["invoice invoice wrong"])[0]
        assert row[vectorizer.vocabulary_["invoice"]] == 1.0

    def test_unseen_terms_are_ignored_at_transform_time(self):
        vectorizer = CountVectorizer().fit(["the invoice is wrong"])
        row = vectorizer.transform(["the invoice is wrong refund"])[0]
        assert "refund" not in names(vectorizer)
        assert set(row) == {vectorizer.vocabulary_["invoice"], vectorizer.vocabulary_["wrong"]}

    def test_document_with_no_known_terms_gives_empty_row(self):
        vectorizer = CountVectorizer().fit(["invoice wrong"])
        assert vectorizer.transform(["completely unrelated"])[0] == {}

    def test_ngram_range_includes_bigrams(self):
        vectorizer = CountVectorizer(
            ngram_range=(1, 2), preprocessor=Preprocessor(remove_stopwords=False)
        ).fit(["alpha beta gamma"])
        assert names(vectorizer) == ["alpha", "alpha beta", "beta", "beta gamma", "gamma"]
        row = vectorizer.transform(["alpha beta gamma"])[0]
        assert len(row) == 5

    def test_unigrams_only_when_ngram_range_is_one(self):
        vectorizer = CountVectorizer(
            ngram_range=(1, 1), preprocessor=Preprocessor(remove_stopwords=False)
        ).fit(["alpha beta"])
        assert "alpha beta" not in vectorizer.vocabulary_

    def test_min_df_drops_rare_terms(self):
        vectorizer = CountVectorizer(min_df=2).fit(DOCS)
        assert "app" in vectorizer.vocabulary_  # in 2 documents
        assert "crashes" not in vectorizer.vocabulary_  # in 1 document

    def test_min_df_as_fraction_of_documents(self):
        vectorizer = CountVectorizer(min_df=0.5).fit(DOCS)
        assert set(names(vectorizer)) == {"app"}  # only term in >= 2 of 3 documents

    def test_max_df_drops_very_common_terms(self):
        docs = ["app crash", "app slow", "app down", "billing wrong"]
        vectorizer = CountVectorizer(
            max_df=0.5, preprocessor=Preprocessor(remove_stopwords=False)
        ).fit(docs)
        assert "app" not in vectorizer.vocabulary_  # df=3 of 4 documents
        assert "billing" in vectorizer.vocabulary_

    def test_max_features_keeps_most_frequent_terms(self):
        vectorizer = CountVectorizer(max_features=2).fit(DOCS)
        assert names(vectorizer) == ["app", "billing"]

    def test_document_frequencies_are_recorded(self):
        vectorizer = CountVectorizer().fit(DOCS)
        assert vectorizer.document_frequencies_["app"] == 2
        assert vectorizer.n_documents_fit_ == 3

    def test_inverse_transform_and_dense_round_trip(self):
        vectorizer = CountVectorizer().fit(DOCS)
        row = vectorizer.transform([DOCS[2]])[0]
        assert vectorizer.inverse_transform(row) == ["billing", "invoice", "wrong"]
        dense = vectorizer.dense(row)
        assert len(dense) == len(vectorizer.vocabulary_)
        assert sum(dense) == 3

    def test_transform_before_fit_raises(self):
        with pytest.raises(RuntimeError):
            CountVectorizer().transform(["anything"])

    def test_fit_on_empty_corpus_raises(self):
        with pytest.raises(ValueError):
            CountVectorizer().fit([])

    def test_fit_transform_matches_fit_then_transform(self):
        a = CountVectorizer().fit_transform(DOCS)
        vectorizer = CountVectorizer().fit(DOCS)
        b = vectorizer.transform(DOCS)
        assert a == b

    def test_invalid_ngram_range_raises(self):
        with pytest.raises(ValueError):
            CountVectorizer(ngram_range=(2, 1))

    def test_get_params_and_set_params(self):
        vectorizer = CountVectorizer().set_params(ngram_range=(1, 2), min_df=2)
        assert vectorizer.ngram_range == (1, 2)
        assert vectorizer.min_df == 2
        with pytest.raises(ValueError):
            vectorizer.set_params(unknown=1)


class TestTfidfVectorizer:
    def test_idf_matches_manual_smoothed_formula(self):
        vectorizer = TfidfVectorizer().fit(DOCS)
        idf = vectorizer.idf_by_term()
        n = len(DOCS)
        # df(app)=2, df(billing)=1
        assert idf["app"] == pytest.approx(math.log((1 + n) / (1 + 2)) + 1)
        assert idf["billing"] == pytest.approx(math.log((1 + n) / (1 + 1)) + 1)
        # a rarer term must have a larger idf
        assert idf["crashes"] > idf["app"]

    def test_unsmoothed_idf_formula(self):
        vectorizer = TfidfVectorizer(smooth_idf=False).fit(DOCS)
        assert vectorizer.idf_by_term()["app"] == pytest.approx(math.log(3 / 2) + 1)

    def test_rows_are_l2_normalized(self):
        rows = TfidfVectorizer().fit_transform(DOCS)
        for row in rows:
            assert sum(value * value for value in row.values()) == pytest.approx(1.0)

    def test_norm_none_keeps_raw_tf_idf(self):
        vectorizer = TfidfVectorizer(norm=None).fit(["invoice invoice wrong"])
        row = vectorizer.transform(["invoice invoice wrong"])[0]
        index = vectorizer.vocabulary_
        assert row[index["invoice"]] == pytest.approx(2.0 * vectorizer.idf_[index["invoice"]])
        assert row[index["wrong"]] == pytest.approx(1.0 * vectorizer.idf_[index["wrong"]])

    def test_sublinear_tf_uses_log_scale(self):
        vectorizer = TfidfVectorizer(sublinear_tf=True, norm=None).fit(["invoice invoice wrong"])
        row = vectorizer.transform(["invoice invoice wrong"])[0]
        index = vectorizer.vocabulary_
        expected = (1 + math.log(2)) * vectorizer.idf_[index["invoice"]]
        assert row[index["invoice"]] == pytest.approx(expected)

    def test_high_idf_for_terms_seen_in_one_document_only(self):
        vectorizer = TfidfVectorizer().fit(DOCS)
        idf = vectorizer.idf_
        assert idf[vectorizer.vocabulary_["upload"]] > idf[vectorizer.vocabulary_["app"]]

    def test_vocabulary_comes_from_training_documents_only(self):
        train = ["invoice payment failed", "app crashes"]
        vectorizer = TfidfVectorizer().fit(train)
        vectorizer.transform(["refund delivery parcel"])
        assert "refund" not in vectorizer.vocabulary_
        assert len(vectorizer.idf_) == len(vectorizer.vocabulary_)

    def test_invalid_norm_raises(self):
        with pytest.raises(ValueError):
            TfidfVectorizer(norm="l1")

    def test_get_params_includes_tfidf_options(self):
        params = TfidfVectorizer(sublinear_tf=True).get_params()
        assert params["sublinear_tf"] is True
        assert params["smooth_idf"] is True
        assert params["norm"] == "l2"
