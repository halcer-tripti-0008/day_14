"""Shared fixtures: the corpus is generated once per test session."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (str(SRC), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from nlp_baseline import (  # noqa: E402
    audit_tickets,
    build_raw_dataset,
    clean_tickets,
    texts_and_labels,
)


@pytest.fixture(scope="session")
def raw_rows():
    """The raw (deliberately dirty) ticket table."""
    return build_raw_dataset(seed=7)


@pytest.fixture(scope="session")
def raw_audit(raw_rows):
    return audit_tickets(raw_rows)


@pytest.fixture(scope="session")
def cleaning_result(raw_rows):
    return clean_tickets(raw_rows)


@pytest.fixture(scope="session")
def clean_rows(cleaning_result):
    return cleaning_result[0]


@pytest.fixture(scope="session")
def texts_and_y(clean_rows):
    return texts_and_labels(clean_rows)
