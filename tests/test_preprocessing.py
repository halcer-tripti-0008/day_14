"""Tests for normalization, tokenization, stop words, stemming and lemmatization."""

import pytest

from nlp_baseline.preprocessing import (
    Preprocessor,
    LightStemmer,
    MiniLemmatizer,
    build_variants,
    describe_preprocessing,
    normalize,
    tokenize,
)


class TestNormalize:
    def test_lowercases_and_strips_punctuation(self):
        assert normalize("The App CRASHES!! On upload.") == "the app crashes on upload"

    def test_collapses_whitespace(self):
        assert normalize("  too   many\t\tspaces \n here ") == "too many spaces here"

    def test_replaces_url_and_email_with_placeholders(self):
        text = normalize("see https://example.com/a?b=1 or mail me at ops@example.com")
        assert "<url>" in text
        assert "<email>" in text
        assert "example.com" not in text

    def test_placeholders_can_be_disabled(self):
        text = normalize("visit https://example.com now", replace_placeholders=False)
        assert "<url>" not in text
        assert "example" in text

    def test_strips_accents(self):
        assert normalize("Café déjà vu") == "cafe deja vu"

    def test_keeps_numbers_by_default(self):
        assert "500" in normalize("error 500 on login")

    def test_numbers_can_be_masked(self):
        assert normalize("error 500 on login", keep_numbers=False) == "error <num> on login"

    def test_lowercase_can_be_disabled(self):
        assert normalize("Mixed Case", lowercase=False) == "Mixed Case"

    @pytest.mark.parametrize("value", [None, float("nan"), 42, ["list"]])
    def test_non_string_input_becomes_empty_document(self, value):
        assert normalize(value) == ""


class TestTokenize:
    def test_splits_on_whitespace(self):
        assert tokenize("the app crashes") == ["the", "app", "crashes"]

    def test_keeps_placeholder_tokens(self):
        assert tokenize("reset <url> for <email>") == ["reset", "<url>", "for", "<email>"]

    def test_empty_string_returns_empty_list(self):
        assert tokenize("") == []


class TestPreprocessor:
    def test_removes_stopwords(self):
        preprocessor = Preprocessor(remove_stopwords=True, min_token_len=2)
        assert preprocessor.transform_document("the invoice for my account") == [
            "invoice",
            "account",
        ]

    def test_stopwords_can_be_kept(self):
        preprocessor = Preprocessor(remove_stopwords=False, min_token_len=2)
        tokens = preprocessor.transform_document("the invoice")
        assert tokens == ["the", "invoice"]

    def test_drops_single_character_tokens(self):
        preprocessor = Preprocessor(remove_stopwords=False, min_token_len=2)
        assert preprocessor.transform_document("a b cd efg") == ["cd", "efg"]

    def test_keeps_placeholders_even_with_high_min_length(self):
        preprocessor = Preprocessor(min_token_len=4, remove_stopwords=False)
        tokens = preprocessor.transform_document("go to <url>")
        assert "<url>" in tokens

    def test_returns_empty_list_for_blank_documents(self):
        preprocessor = Preprocessor()
        assert preprocessor.transform_document("") == []
        assert preprocessor.transform_document(None) == []

    def test_transform_maps_over_documents(self):
        preprocessor = Preprocessor()
        result = preprocessor.transform(["my invoice is wrong", ""])
        assert result[0] == ["invoice", "wrong"]
        assert result[1] == []

    def test_is_stateless_and_frozen(self):
        preprocessor = Preprocessor()
        assert preprocessor.fit(["anything"]).transform_document("my invoice") == ["invoice"]
        assert preprocessor.fit_transform(["my invoice"]) == [["invoice"]]
        with pytest.raises(Exception):
            preprocessor.lowercase = False  # frozen dataclass

    def test_transform_is_deterministic(self):
        preprocessor = Preprocessor(lemmatize=True)
        text = "Billing tickets were not paid for order 12345"
        assert preprocessor.transform_document(text) == preprocessor.transform_document(text)

    def test_lemmatize_flag_normalizes_plurals(self):
        preprocessor = Preprocessor(lemmatize=True, min_token_len=2)
        assert preprocessor.transform_document("invoices tickets") == ["invoice", "ticket"]

    def test_stem_flag_reduces_word_forms(self):
        preprocessor = Preprocessor(stem=True, min_token_len=2)
        tokens = preprocessor.transform_document("billing billed bills")
        assert len(set(tokens)) == 1


class TestStemmer:
    @pytest.mark.parametrize(
        "word,expected",
        [
            ("billing", "bill"),
            ("billed", "bill"),
            ("shipping", "ship"),
            ("tickets", "ticket"),
            ("notifications", "notification"),
        ],
    )
    def test_known_suffixes(self, word, expected):
        assert LightStemmer().stem(word) == expected

    @pytest.mark.parametrize("word", ["is", "api", "<url>", "crash"])
    def test_short_or_special_tokens_are_untouched(self, word):
        assert LightStemmer().stem(word) == word

    def test_stemming_is_idempotent(self):
        stemmer = LightStemmer()
        once = stemmer.stem("shipping")
        assert stemmer.stem(once) == once


class TestLemmatizer:
    @pytest.mark.parametrize(
        "word,expected",
        [
            ("invoices", "invoice"),
            ("tickets", "ticket"),
            ("boxes", "box"),
            ("policies", "policy"),
            ("paid", "pay"),
            ("children", "child"),
        ],
    )
    def test_known_forms(self, word, expected):
        assert MiniLemmatizer().lemmatize(word) == expected

    @pytest.mark.parametrize("word", ["class", "address", "gas"])
    def test_ss_words_are_not_truncated(self, word):
        assert MiniLemmatizer().lemmatize(word) == word

    def test_placeholder_is_untouched(self):
        assert MiniLemmatizer().lemmatize("<email>") == "<email>"


class TestVariants:
    def test_three_variants_with_distinct_flags(self):
        variants = build_variants()
        assert set(variants) == {"raw", "stopwords+lemma", "stopwords+stem"}
        assert variants["raw"].remove_stopwords is False
        assert variants["stopwords+lemma"].lemmatize is True
        assert variants["stopwords+stem"].stem is True

    def test_describe_preprocessing_lists_switches(self):
        described = describe_preprocessing(Preprocessor())
        assert any("lowercase=True" in item for item in described)
        assert any("remove stop words" in item for item in described)
