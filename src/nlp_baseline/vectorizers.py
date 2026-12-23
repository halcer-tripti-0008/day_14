"""Sparse text vectorizers: Bag-of-Words (with n-grams) and TF-IDF.

Both vectorizers are *fit on training documents only* and store everything they
learn (vocabulary, document frequencies, IDF weights) as attributes, so a
downstream classifier can never see test-set statistics.  This is the
leakage-awareness requirement of the task; ``tests/test_pipeline.py`` asserts
that IDF values equal a manual computation over the training documents.

Rows are returned as ``list[dict[int, float]]`` - one sparse dict per document
mapping feature index -> value, which is the moral equivalent of a scipy CSR
row without the dependency.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple, Union

from .preprocessing import Preprocessor

SparseRow = Dict[int, float]


def _as_int(value: float, *, mode: str) -> int:
    """Convert a float document-frequency threshold into a document count."""
    if mode == "min":
        return max(1, int(math.ceil(value)))
    return int(math.floor(value))


class CountVectorizer:
    """Bag-of-Words / n-gram count vectorizer with a sklearn-like API."""

    def __init__(
        self,
        ngram_range: Tuple[int, int] = (1, 1),
        min_df: Union[int, float] = 1,
        max_df: Union[int, float] = 1.0,
        max_features: Optional[int] = None,
        binary: bool = False,
        preprocessor: Optional[Preprocessor] = None,
    ) -> None:
        if ngram_range[0] < 1 or ngram_range[1] < ngram_range[0]:
            raise ValueError("ngram_range must satisfy 1 <= low <= high")
        if max_features is not None and max_features < 1:
            raise ValueError("max_features must be >= 1 or None")
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.max_features = max_features
        self.binary = binary
        self.preprocessor = preprocessor if preprocessor is not None else Preprocessor()
        self.vocabulary_: Dict[str, int] = {}
        self.document_frequencies_: Dict[str, int] = {}
        self.n_documents_fit_: int = 0
        self.fitted_: bool = False

    # ------------------------------------------------------------------ utils
    def _tokens(self, document) -> List[str]:
        if isinstance(document, str):
            return self.preprocessor.transform_document(document)
        if document is None:
            return []
        return [str(token) for token in document]

    def _analyze(self, document) -> List[str]:
        """Return every 1..n-gram term present in one document."""
        tokens = self._tokens(document)
        low, high = self.ngram_range
        terms: List[str] = []
        for n in range(low, high + 1):
            if n == 1:
                terms.extend(tokens)
            elif len(tokens) >= n:
                terms.extend(" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
        return terms

    def get_feature_names_out(self) -> List[str]:
        self._check_fitted()
        return [term for term, _ in sorted(self.vocabulary_.items(), key=lambda kv: kv[1])]

    # kept for sklearn familiarity
    def get_feature_names(self) -> List[str]:
        return self.get_feature_names_out()

    def _check_fitted(self) -> None:
        if not self.fitted_:
            raise RuntimeError(f"{type(self).__name__} is not fitted yet - call fit() first")

    # ------------------------------------------------------------------- core
    def fit(self, documents: Iterable, y=None) -> "CountVectorizer":
        documents = list(documents)
        if not documents:
            raise ValueError("cannot fit a vectorizer on zero documents")

        document_frequencies: Counter = Counter()
        for document in documents:
            document_frequencies.update(set(self._analyze(document)))

        n_documents = len(documents)
        min_count = self._threshold(self.min_df, n_documents, mode="min")
        max_count = self._threshold(self.max_df, n_documents, mode="max")

        kept = {
            term: df
            for term, df in document_frequencies.items()
            if min_count <= df <= max_count
        }
        if not kept:
            # never produce an empty vocabulary: fall back to all observed terms
            kept = dict(document_frequencies)

        if self.max_features is not None and len(kept) > self.max_features:
            ranked = sorted(kept.items(), key=lambda kv: (-kv[1], kv[0]))
            kept = dict(ranked[: self.max_features])

        self.document_frequencies_ = dict(kept)
        self.vocabulary_ = {term: index for index, term in enumerate(sorted(kept))}
        self.n_documents_fit_ = n_documents
        self.fitted_ = True
        return self

    def _threshold(self, value: Union[int, float], n_documents: int, *, mode: str) -> int:
        if isinstance(value, bool):  # guard against accidental True/False
            raise TypeError("min_df/max_df must be int or float, not bool")
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            if not 0.0 <= value <= 1.0 and mode == "min":
                raise ValueError("float min_df must be in [0, 1]")
            return _as_int(value * n_documents, mode=mode)
        raise TypeError("min_df/max_df must be int or float")

    def transform(self, documents: Iterable) -> List[SparseRow]:
        self._check_fitted()
        rows: List[SparseRow] = []
        for document in documents:
            counts = Counter(self._analyze(document))
            row: SparseRow = {}
            for term, count in counts.items():
                index = self.vocabulary_.get(term)
                if index is None:  # unseen term -> ignored (no leakage, no crash)
                    continue
                row[index] = 1.0 if self.binary else float(count)
            rows.append(row)
        return rows

    def fit_transform(self, documents: Iterable, y=None) -> List[SparseRow]:
        return self.fit(documents, y).transform(documents)

    # ------------------------------------------------------------- inspection
    def inverse_transform(self, row: SparseRow) -> List[str]:
        """Feature names present in one sparse row (used when inspecting vectors)."""
        names = self.get_feature_names_out()
        return [names[index] for index in sorted(row)]

    def dense(self, row: SparseRow) -> List[float]:
        """Dense list for one row - handy for printing a feature vector."""
        width = len(self.vocabulary_)
        vector = [0.0] * width
        for index, value in row.items():
            vector[index] = value
        return vector

    def get_params(self) -> Dict[str, object]:
        return {
            "ngram_range": self.ngram_range,
            "min_df": self.min_df,
            "max_df": self.max_df,
            "max_features": self.max_features,
            "binary": self.binary,
            "preprocessor": self.preprocessor,
        }

    def set_params(self, **params) -> "CountVectorizer":
        for key, value in params.items():
            if key not in self.get_params():
                raise ValueError(f"unknown parameter {key!r}")
            setattr(self, key, value)
        return self


class TfidfVectorizer(CountVectorizer):
    """TF-IDF vectorizer: ``tf * idf`` with optional sub-linear TF and L2 norm.

    Defaults follow the textbook (and sklearn) conventions::

        idf(t) = ln((1 + n) / (1 + df(t))) + 1      # smoothed
        tf(t,d) = count(t,d)                        # or 1 + ln(count) if sublinear
        x(t,d) = tf * idf                           # then L2-normalised per row
    """

    def __init__(
        self,
        ngram_range: Tuple[int, int] = (1, 1),
        min_df: Union[int, float] = 1,
        max_df: Union[int, float] = 1.0,
        max_features: Optional[int] = None,
        binary: bool = False,
        preprocessor: Optional[Preprocessor] = None,
        sublinear_tf: bool = False,
        smooth_idf: bool = True,
        norm: Optional[str] = "l2",
    ) -> None:
        super().__init__(
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            max_features=max_features,
            binary=binary,
            preprocessor=preprocessor,
        )
        if norm not in (None, "l2"):
            raise ValueError("norm must be 'l2' or None")
        self.sublinear_tf = sublinear_tf
        self.smooth_idf = smooth_idf
        self.norm = norm
        self.idf_: List[float] = []

    def fit(self, documents: Iterable, y=None) -> "TfidfVectorizer":
        super().fit(documents, y)
        names = self.get_feature_names_out()
        n_documents = self.n_documents_fit_
        idf: List[float] = []
        for term in names:
            df = self.document_frequencies_[term]
            if self.smooth_idf:
                value = math.log((1.0 + n_documents) / (1.0 + df)) + 1.0
            else:
                value = math.log(n_documents / df) + 1.0
            idf.append(value)
        self.idf_ = idf
        return self

    def transform(self, documents: Iterable) -> List[SparseRow]:
        counts = super().transform(documents)
        rows: List[SparseRow] = []
        for count_row in counts:
            row: SparseRow = {}
            for index, count in count_row.items():
                tf = 1.0 + math.log(count) if (self.sublinear_tf and count > 0) else count
                value = tf * self.idf_[index]
                if value:
                    row[index] = value
            if self.norm == "l2" and row:
                norm = math.sqrt(sum(value * value for value in row.values()))
                if norm:
                    row = {index: value / norm for index, value in row.items()}
            rows.append(row)
        return rows

    def idf_by_term(self) -> Dict[str, float]:
        """``term -> idf`` mapping for inspection and tests."""
        return dict(zip(self.get_feature_names_out(), self.idf_))

    def get_params(self) -> Dict[str, object]:
        params = super().get_params()
        params.update(
            {
                "sublinear_tf": self.sublinear_tf,
                "smooth_idf": self.smooth_idf,
                "norm": self.norm,
            }
        )
        return params
