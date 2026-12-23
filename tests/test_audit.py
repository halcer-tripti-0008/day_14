"""Task A tests: the audit must find every defect that was injected on purpose."""

import json

import pytest

from nlp_baseline.audit import AuditReport, audit_tickets, clean_tickets
from nlp_baseline.dataset import CLASSES
from nlp_baseline.preprocessing import Preprocessor


class TestAuditOnRawData:
    def test_row_count_includes_the_injected_rows(self, raw_rows):
        # 285 generated (billing 120, technical 90, account 45, delivery 30) + 14 dirty
        assert len(raw_rows) == 299

    def test_all_four_classes_are_present(self, raw_audit):
        assert set(raw_audit.label_counts) == set(CLASSES)

    def test_detects_empty_descriptions(self, raw_audit):
        assert raw_audit.n_empty == 3

    def test_detects_missing_label(self, raw_audit):
        assert raw_audit.missing_label_count == 1

    def test_detects_very_short_descriptions(self, raw_audit):
        assert raw_audit.n_short == 3

    def test_detects_exact_duplicates(self, raw_audit):
        # 3 injected copies + 2 conflicting copies of an existing text
        assert len(raw_audit.exact_duplicate_groups) == 5

    def test_detects_normalized_duplicates(self, raw_audit):
        # 3 exact + 2 near-duplicates that differ only in case/spacing/punctuation
        assert len(raw_audit.duplicate_groups) == 5

    def test_detects_conflicting_labels(self, raw_audit):
        assert len(raw_audit.conflicting_groups) == 2

    def test_flags_quality_problems(self, raw_audit):
        assert raw_audit.has_quality_problems is True

    def test_reports_class_imbalance(self, raw_audit):
        assert raw_audit.class_imbalance_ratio > 3.0
        assert any("imbalance" in warning for warning in raw_audit.warnings)

    def test_issues_are_human_readable(self, raw_audit):
        joined = " | ".join(raw_audit.issues)
        assert "no label" in joined
        assert "empty description" in joined
        assert "fewer than" in joined
        assert "duplicate" in joined
        assert "conflicting labels" in joined

    def test_majority_class_is_billing(self, raw_audit):
        assert max(raw_audit.label_counts, key=raw_audit.label_counts.get) == "billing"

    def test_as_dict_is_json_serialisable(self, raw_audit):
        payload = json.loads(json.dumps(raw_audit.as_dict()))
        assert payload["n_rows"] == 299
        assert payload["empty_descriptions"] == 3
        assert payload["conflicting_groups"] == raw_audit.conflicting_groups

    def test_render_contains_the_headline_numbers(self, raw_audit):
        rendered = raw_audit.render()
        assert "Label audit" in rendered
        assert "rows: 299" in rendered
        assert "conflicting-label groups: 2" in rendered


class TestCleaning:
    def test_cleaning_removes_all_defects(self, clean_rows, cleaning_result):
        _, log = cleaning_result
        assert log["input_rows"] == 299
        assert log["dropped_missing_label"] == 1
        assert log["dropped_empty"] == 3
        assert log["dropped_short"] == 3
        assert log["dropped_duplicate"] == 5
        assert log["dropped_conflict"] == 4  # both copies of both conflicting texts
        assert log["output_rows"] == 283
        assert len(clean_rows) == 283

    def test_clean_data_passes_its_own_audit(self, clean_rows):
        report = audit_tickets(clean_rows)
        assert report.n_empty == 0
        assert report.n_short == 0
        assert report.missing_label_count == 0
        assert report.duplicate_groups == []
        assert report.conflicting_groups == []
        assert report.has_quality_problems is False

    def test_clean_data_keeps_every_class(self, clean_rows):
        assert set(row["label"] for row in clean_rows) == set(CLASSES)

    def test_clean_data_has_no_blank_descriptions(self, clean_rows):
        assert all(row["description"].strip() for row in clean_rows)

    def test_clean_data_has_no_duplicate_descriptions(self, clean_rows):
        texts = [row["description"] for row in clean_rows]
        assert len(texts) == len(set(texts))

    def test_conflicting_text_is_removed_entirely(self, raw_rows, raw_audit, clean_rows):
        preprocessor = Preprocessor()
        conflict_group = raw_audit.conflicting_groups[0]
        conflict_key = " ".join(preprocessor.transform_document(raw_rows[conflict_group[0]]["description"]))
        remaining = {
            " ".join(preprocessor.transform_document(row["description"])) for row in clean_rows
        }
        assert conflict_key not in remaining

    def test_cleaning_is_idempotent(self, clean_rows):
        again, log = clean_tickets(clean_rows)
        assert len(again) == len(clean_rows)
        assert log["dropped_duplicate"] == 0
        assert log["dropped_conflict"] == 0
        assert log["dropped_empty"] == 0

    def test_conflicts_can_be_kept_if_requested(self, raw_rows):
        kept, log = clean_tickets(raw_rows, drop_conflicts=False)
        assert log["dropped_conflict"] == 0
        assert len(kept) == 287
        assert audit_tickets(kept).conflicting_groups


class TestAuditEdgeCases:
    def test_clean_input_has_no_issues(self):
        rows = [
            {"description": "my invoice was charged twice this month", "label": "billing"},
            {"description": "the app crashes when I upload a file", "label": "technical"},
        ]
        report = audit_tickets(rows)
        assert report.issues == []
        assert report.has_quality_problems is False
        assert report.class_imbalance_ratio == 1.0

    def test_accepts_alternative_column_names(self):
        rows = [
            {"text": "my invoice was charged twice this month", "category": "billing"},
            {"text": "the app crashes when I upload a file", "category": "technical"},
        ]
        report = audit_tickets(rows)
        assert report.label_counts == {"billing": 1, "technical": 1}

    def test_rows_without_a_recognisable_text_column_count_as_empty(self):
        report = audit_tickets([{"label": "billing"}])
        assert report.n_empty == 1

    def test_min_tokens_is_configurable(self):
        rows = [{"description": "two words", "label": "billing"}]
        assert audit_tickets(rows, min_tokens=3).n_short == 1
        assert audit_tickets(rows, min_tokens=2).n_short == 0

    def test_report_defaults_are_empty(self):
        report = AuditReport()
        assert report.as_dict()["n_rows"] == 0
        assert "no label-quality problems detected" in report.render()

    def test_single_class_corpus_is_not_an_error(self):
        rows = [{"description": "my invoice was charged twice", "label": "billing"}] * 2
        report = audit_tickets(rows)
        assert report.class_imbalance_ratio == 1.0
        assert report.n_duplicate_groups == 1


@pytest.mark.parametrize("min_tokens", [1, 2, 3, 5])
def test_cleaning_never_returns_short_rows(min_tokens, raw_rows):
    rows, _ = clean_tickets(raw_rows, min_tokens=min_tokens)
    preprocessor = Preprocessor()
    assert all(
        len(preprocessor.transform_document(row["description"])) >= min_tokens for row in rows
    )
