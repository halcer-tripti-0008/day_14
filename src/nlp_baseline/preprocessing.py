"""Text preprocessing: normalization, tokenization, stop words, stemming, lemmatization.

Design notes (these are the "explain your preprocessing choices" answers):

* **Normalization is deliberately conservative.**  We lowercase, strip accents
  and collapse punctuation/whitespace, but we do *not* throw away numbers or
  rare words: order ids, amounts and error codes ("error 500", "invoice 88")
  are strong signals for ticket triage.  Replacing them with a single
  ``<num>`` token is available (``keep_numbers=False``) but off by default,
  because it collapses "charged twice" and "charged 40" into the same feature.
* **Placeholders instead of deletion.**  URLs and e-mails become ``<url>`` /
  ``<email>`` tokens.  Deleting them loses the fact that a URL existed, which
  is itself a signal (e.g. "the reset link in the e-mail does not work").
* **Stop words are removed** because ticket descriptions are short and
  function words dominate counts; removing them raises the relative weight of
  content words and shrinks the vocabulary.
* **Stemming / lemmatization are optional and off by default.**  Both reduce
  vocabulary ("tickets" / "ticket" / "ticketing" -> one feature) but they hurt
  interpretability and can merge semantically different words ("billing" ->
  "bill" is fine, "pricing" -> "pric" is not).  ``LightStemmer`` is a suffix
  stripper, not Porter; ``MiniLemmatizer`` is a small dictionary + plural
  rule set, not WordNet.  The experiment in ``run_experiment.py`` reports all
  three variants so the trade-off is measured rather than assumed.
* **Nothing here is "fit" on data.**  All preprocessing in this module is a
  stateless pure function, so it cannot leak information from test to train.
  Everything that *is* fit (vocabulary, document frequencies, IDF, priors)
  lives in the vectorizer/classifier and is fitted on training data only -
  see ``pipeline.py`` and ``tests/test_pipeline.py``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, List, Sequence

URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
NON_WORD_RE = re.compile(r"[^a-z0-9<>]+", re.IGNORECASE)
TOKEN_RE = re.compile(r"<[a-z]+>|[a-z0-9]+", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")

STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are aren as at be
    because been before being below between both but by can cannot could
    couldn did didn do does doesn doing don down during each few for from
    further had hadn has hasn have haven having he her here hers herself him
    himself his how i if in into is isn it its itself just me more most my
    myself no nor not now of off on once only or other our ours ourselves out
    over own same shan she should shouldn so some such than that the their
    theirs them themselves then there these they this those through to too
    under until up very was wasn we were weren what when where which while who
    whom why will with won would wouldn you your yours yourself yourselves
    """.split()
)


def normalize(
    text: object,
    *,
    lowercase: bool = True,
    strip_accents: bool = True,
    replace_placeholders: bool = True,
    keep_numbers: bool = True,
) -> str:
    """Normalize raw text into a lowercase, punctuation-free string.

    Non-string input (``None``, ``NaN`` floats from a CSV, numbers) is treated
    as an empty document instead of raising, because real ticket exports
    contain blanks.
    """
    if not isinstance(text, str):
        return ""
    out = text
    if replace_placeholders:
        out = URL_RE.sub(" <url> ", out)
        out = EMAIL_RE.sub(" <email> ", out)
    if strip_accents:
        out = unicodedata.normalize("NFKD", out)
        out = "".join(ch for ch in out if not unicodedata.combining(ch))
    if lowercase:
        out = out.lower()
    if not keep_numbers:
        out = NUMBER_RE.sub(" <num> ", out)
    out = NON_WORD_RE.sub(" ", out)
    out = WHITESPACE_RE.sub(" ", out)
    return out.strip()


def tokenize(text: str) -> List[str]:
    """Split normalized text into tokens, keeping ``<url>``-style placeholders."""
    if not text:
        return []
    return TOKEN_RE.findall(text)


class LightStemmer:
    """Small deterministic suffix-stripping stemmer (a Porter stand-in).

    It is intentionally simple: it only handles the handful of English
    suffixes that matter for ticket vocabulary, never stems a word shorter
    than 4 characters, applies at most three passes (so "billings" -> "bill")
    and leaves ``<placeholder>`` tokens untouched.
    """

    _RULES = (
        ("sses", "ss"),
        ("ies", "y"),
        ("ied", "y"),
        ("ingly", ""),
        ("edly", ""),
        ("es", ""),
        ("s", ""),
        ("ing", ""),
        ("ed", ""),
        ("ness", ""),
        ("ment", ""),
        ("ational", "ate"),
        ("ization", "ize"),
        ("ly", ""),
    )

    def stem(self, token: str) -> str:
        if not token or token.startswith("<") or not token.isalpha() or len(token) <= 3:
            return token
        current = token
        for _ in range(3):
            changed = False
            for suffix, replacement in self._RULES:
                if not current.endswith(suffix):
                    continue
                # "class"/"address" keep their double s
                if suffix == "s" and current.endswith("ss"):
                    continue
                candidate = current[: len(current) - len(suffix)] + replacement
                if len(candidate) < 3:
                    continue
                # undo doubled consonants introduced by stripping ("shipping" -> "shipp")
                if (
                    len(candidate) >= 4
                    and candidate[-1] == candidate[-2]
                    and candidate[-1] not in "lsz"
                ):
                    candidate = candidate[:-1]
                if candidate == current:
                    continue
                current = candidate
                changed = True
                break
            if not changed:
                break
        return current


class MiniLemmatizer:
    """Dictionary + rule based lemmatizer (a WordNet stand-in)."""

    _IRREGULAR = {
        "children": "child",
        "men": "man",
        "women": "woman",
        "people": "person",
        "feet": "foot",
        "teeth": "tooth",
        "mice": "mouse",
        "is": "be",
        "are": "be",
        "am": "be",
        "was": "be",
        "were": "be",
        "been": "be",
        "being": "be",
        "has": "have",
        "had": "have",
        "does": "do",
        "did": "do",
        "done": "do",
        "got": "get",
        "gotten": "get",
        "sent": "send",
        "paid": "pay",
        "made": "make",
        "took": "take",
        "taken": "take",
        "given": "give",
        "went": "go",
        "gone": "go",
        "saw": "see",
        "seen": "see",
        "came": "come",
        "found": "find",
        "lost": "lose",
        "left": "leave",
        "broke": "break",
        "broken": "break",
        "kept": "keep",
        "bought": "buy",
        "said": "say",
        "data": "data",
    }

    def lemmatize(self, token: str) -> str:
        if not token or token.startswith("<"):
            return token
        if token in self._IRREGULAR:
            return self._IRREGULAR[token]
        if not token.isalpha() or len(token) <= 3:
            return token
        if token.endswith("ies") and len(token) > 4:
            return token[:-3] + "y"
        if token.endswith(("sses", "shes", "ches", "xes", "zes")):
            return token[:-2]
        if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
            return token[:-1]
        return token


@dataclass(frozen=True)
class Preprocessor:
    """Configurable, stateless text -> token-list transformer.

    Frozen so a configured instance is safe to share between pipeline steps
    and cannot be mutated after the experiment config was written down.
    """

    lowercase: bool = True
    strip_accents: bool = True
    replace_placeholders: bool = True
    keep_numbers: bool = True
    remove_stopwords: bool = True
    min_token_len: int = 2
    lemmatize: bool = False
    stem: bool = False
    stopwords: frozenset = field(default=STOPWORDS, compare=False, repr=False)
    _stemmer: LightStemmer = field(default_factory=LightStemmer, compare=False, repr=False)
    _lemmatizer: MiniLemmatizer = field(default_factory=MiniLemmatizer, compare=False, repr=False)

    def transform_document(self, text: object) -> List[str]:
        """Normalize, tokenize and filter a single document."""
        normalized = normalize(
            text,
            lowercase=self.lowercase,
            strip_accents=self.strip_accents,
            replace_placeholders=self.replace_placeholders,
            keep_numbers=self.keep_numbers,
        )
        tokens: List[str] = []
        for token in tokenize(normalized):
            is_placeholder = token.startswith("<")
            if self.remove_stopwords and token in self.stopwords:
                continue
            if not is_placeholder and len(token) < self.min_token_len:
                continue
            if self.lemmatize:
                token = self._lemmatizer.lemmatize(token)
            if self.stem:
                token = self._stemmer.stem(token)
            # re-check after transformation ("does" -> "doe" style artifacts)
            if self.remove_stopwords and token in self.stopwords:
                continue
            if not token.startswith("<") and len(token) < self.min_token_len:
                continue
            tokens.append(token)
        return tokens

    def transform(self, texts: Iterable[object]) -> List[List[str]]:
        """Transform an iterable of documents into token lists."""
        return [self.transform_document(text) for text in texts]

    # convenience for sklearn-style usage in a Pipeline
    def fit(self, texts, y=None):  # noqa: D401 - stateless
        return self

    def fit_transform(self, texts, y=None):
        return self.transform(texts)


def build_variants() -> dict:
    """The three preprocessing variants compared by the experiment."""
    return {
        "raw": Preprocessor(remove_stopwords=False, lemmatize=False, stem=False),
        "stopwords+lemma": Preprocessor(remove_stopwords=True, lemmatize=True, stem=False),
        "stopwords+stem": Preprocessor(remove_stopwords=True, lemmatize=False, stem=True),
    }


def describe_preprocessing(preprocessor: Preprocessor) -> Sequence[str]:
    """Human readable summary of the active switches (used in the report)."""
    flags = [
        ("lowercase", preprocessor.lowercase),
        ("strip accents", preprocessor.strip_accents),
        ("placeholder replacement", preprocessor.replace_placeholders),
        ("keep numbers", preprocessor.keep_numbers),
        ("remove stop words", preprocessor.remove_stopwords),
        ("lemmatize", preprocessor.lemmatize),
        ("stem", preprocessor.stem),
    ]
    return [f"{name}={value}" for name, value in flags]
