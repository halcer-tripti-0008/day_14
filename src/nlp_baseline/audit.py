"""Task A - audit label quality before modelling.

An NLP classifier can only be as good as its labels.  This module inspects the
raw ticket export for the four problems that actually occur in practice:

1. **Missing / empty descriptions** - nothing to learn from, and they silently
   become all-zero feature rows that the model must still classify.
2. **Duplicates** - exact and "normalized" duplicates (same text after
   lowercase/punctuation normalization).  Duplicates leak across a random
   train/test split and inflate the score.
3. **Conflicting labels** - the same (normalized) text carrying two different
   labels.  This is label noise: no model can be right on both copies, so the
   ceiling of any accuracy number is below 1.0.
4. **Very short descriptions** - one or two tokens carry almost no signal and
   mostly add noise to the vocabulary.

Class counts and the majority/minority ratio are reported too, because they
decide which metric is appropriate (macro-F1 rather than accuracy here).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .evaluation import label_distribution
from .preprocessing import Preprocessor

TEXT_KEYS = ("description", "text", "body", "ticket_description")
LABEL_KEYS = ("label", "category", "queue", "target")


def _text(row: Dict[str, object]) -> str:
    for key in TEXT_KEYS:
        if key in row:
            value = row[key]
            return value if isinstance(value, str) else ("" if value is None else str(value))
    return ""


def _label(row: Dict[str, object]) -> str:
    for key in LABEL_KEYS:
        if key in row:
            value = row[key]
            return "" if value is None else str(value).strip()
    return ""


@dataclass
class AuditReport:
    """Structured result of the label audit (JSON-serialisable via as_dict)."""

    n_rows: int = 0
    label_counts: Dict[str, int] = field(default_factory=dict)
    missing_label_count: int = 0
    empty_description_indices: List[int] = field(default_factory=list)
    short_description_indices: List[int] = field(default_factory=list)
    duplicate_groups: List[List[int]] = field(default_factory=list)
    exact_duplicate_groups: List[List[int]] = field(default_factory=list)
    conflicting_groups: List[List[int]] = field(default_factory=list)
    class_imbalance_ratio: float = 0.0
    min_tokens: int = 3
    issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    # ------------------------------------------------------------------ views
    @property
    def n_empty(self) -> int:
        return len(self.empty_description_indices)

    @property
    def n_short(self) -> int:
        return len(self.short_description_indices)

    @property
    def n_duplicate_groups(self) -> int:
        return len(self.duplicate_groups)

    @property
    def n_conflicting_groups(self) -> int:
        return len(self.conflicting_groups)

    @property
    def has_quality_problems(self) -> bool:
        return bool(
            self.n_empty
            or self.n_short
            or self.duplicate_groups
            or self.conflicting_groups
            or self.missing_label_count
        )

    def as_dict(self) -> Dict[str, object]:
        return {
            "n_rows": self.n_rows,
            "label_counts": dict(self.label_counts),
            "missing_label_count": self.missing_label_count,
            "empty_descriptions": len(self.empty_description_indices),
            "short_descriptions": len(self.short_description_indices),
            "duplicate_groups": [list(group) for group in self.duplicate_groups],
            "exact_duplicate_groups": [list(group) for group in self.exact_duplicate_groups],
            "conflicting_groups": [list(group) for group in self.conflicting_groups],
            "class_imbalance_ratio": round(self.class_imbalance_ratio, 4),
            "min_tokens": self.min_tokens,
            "has_quality_problems": self.has_quality_problems,
            "issues": list(self.issues),
            "warnings": list(self.warnings),
        }

    def render(self) -> str:
        """Human readable audit block for logs and the report file."""
        lines = ["Label audit", "=" * 60, f"rows: {self.n_rows}"]
        lines.append("class counts:")
        for label, count in self.label_counts.items():
            share = count / max(1, sum(self.label_counts.values()))
            lines.append(f"  {label:<12} {count:>5}  ({share:.1%})")
        lines.append(f"missing labels: {self.missing_label_count}")
        lines.append(f"empty descriptions: {self.n_empty}")
        lines.append(f"short descriptions (< {self.min_tokens} tokens): {self.n_short}")
        lines.append(f"duplicate groups (same label): {self.n_duplicate_groups}")
        lines.append(f"conflicting-label groups: {self.n_conflicting_groups}")
        lines.append(f"majority/minority ratio: {self.class_imbalance_ratio:.2f}")
        lines.append("")
        lines.append("findings:")
        if self.issues:
            lines.extend(f"  - {issue}" for issue in self.issues)
        else:
            lines.append("  - no label-quality problems detected")
        if self.warnings:
            lines.append("warnings (design constraints, not defects):")
            lines.extend(f"  - {warning}" for warning in self.warnings)
        return "\n".join(lines)


def audit_tickets(
    rows: Sequence[Dict[str, object]],
    min_tokens: int = 3,
    preprocessor: Optional[Preprocessor] = None,
) -> AuditReport:
    """Audit raw ticket rows for label-quality problems."""
    preprocessor = preprocessor or Preprocessor()
    report = AuditReport(n_rows=len(rows), min_tokens=min_tokens)

    normalized_groups: Dict[str, List[int]] = {}
    raw_groups: Dict[str, List[int]] = {}
    labels_seen: List[str] = []

    for index, row in enumerate(rows):
        text = _text(row)
        label = _label(row)

        if label:
            labels_seen.append(label)
        else:
            report.missing_label_count += 1

        tokens = preprocessor.transform_document(text)
        if not text.strip() or not tokens:
            report.empty_description_indices.append(index)
            continue
        if len(tokens) < min_tokens:
            report.short_description_indices.append(index)

        key = " ".join(tokens)
        normalized_groups.setdefault(key, []).append(index)
        raw_key = text.strip()
        raw_groups.setdefault(raw_key, []).append(index)

    report.label_counts = label_distribution(labels_seen)

    for group in raw_groups.values():
        if len(group) > 1:
            report.exact_duplicate_groups.append(sorted(group))

    for group in normalized_groups.values():
        if len(group) < 2:
            continue
        distinct_labels = {_label(rows[i]) for i in group}
        if len(distinct_labels) > 1:
            report.conflicting_groups.append(sorted(group))
        else:
            report.duplicate_groups.append(sorted(group))

    if report.label_counts:
        counts = list(report.label_counts.values())
        report.class_imbalance_ratio = (
            max(counts) / min(counts) if min(counts) > 0 else float("inf")
        )

    # --------------------------------------------------------------- findings
    issues = report.issues
    if report.missing_label_count:
        issues.append(f"{report.missing_label_count} rows have no label")
    if report.n_empty:
        issues.append(f"{report.n_empty} rows have an empty description")
    if report.n_short:
        issues.append(
            f"{report.n_short} rows have fewer than {min_tokens} usable tokens"
        )
    if report.exact_duplicate_groups:
        issues.append(
            f"{len(report.exact_duplicate_groups)} exact duplicate groups "
            f"({sum(len(g) - 1 for g in report.exact_duplicate_groups)} redundant rows)"
        )
    if report.duplicate_groups:
        issues.append(
            f"{len(report.duplicate_groups)} normalized duplicate groups "
            "(same text after normalization, same label)"
        )
    if report.conflicting_groups:
        issues.append(
            f"{len(report.conflicting_groups)} groups carry conflicting labels "
            "- irreducible label noise"
        )
    if report.class_imbalance_ratio > 2.0:
        report.warnings.append(
            f"class imbalance {report.class_imbalance_ratio:.2f}:1 "
            "- report macro-F1 alongside accuracy"
        )
    if report.label_counts and min(report.label_counts.values()) < 30:
        report.warnings.append(
            "at least one class has fewer than 30 examples - per-class scores are noisy"
        )
    return report


def clean_tickets(
    rows: Sequence[Dict[str, object]],
    min_tokens: int = 3,
    preprocessor: Optional[Preprocessor] = None,
    drop_conflicts: bool = True,
) -> tuple:
    """Remove unusable rows and return ``(clean_rows, log)``.

    Removal order (documented so the numbers are reproducible):
    empty/missing label -> too short -> duplicate (keep first occurrence) ->
    conflicting-label groups (dropped entirely when ``drop_conflicts``).
    """
    preprocessor = preprocessor or Preprocessor()
    log = {
        "input_rows": len(rows),
        "dropped_missing_label": 0,
        "dropped_empty": 0,
        "dropped_short": 0,
        "dropped_duplicate": 0,
        "dropped_conflict": 0,
        "output_rows": 0,
    }

    kept: List[Dict[str, object]] = []
    seen_text: Dict[str, str] = {}  # normalized text -> label of the kept row
    text_of: Dict[int, str] = {}
    kept_indices: List[int] = []

    # pass 1: validity + exact/normalized duplicates with the same label
    for index, row in enumerate(rows):
        text = _text(row)
        label = _label(row)
        if not label:
            log["dropped_missing_label"] += 1
            continue
        tokens = preprocessor.transform_document(text)
        if not text.strip() or not tokens:
            log["dropped_empty"] += 1
            continue
        if len(tokens) < min_tokens:
            log["dropped_short"] += 1
            continue
        key = " ".join(tokens)
        if key in seen_text:
            # same text, different label -> label conflict, handled in pass 2
            if seen_text[key] == label:
                log["dropped_duplicate"] += 1
                continue
        else:
            seen_text[key] = label
        kept.append(dict(row))
        kept_indices.append(index)
        text_of[len(kept) - 1] = key

    # pass 2: conflicting labels (needs the full picture of the raw rows)
    if drop_conflicts:
        conflicts_by_key: Dict[str, set] = {}
        for row in rows:
            label = _label(row)
            if not label:
                continue
            tokens = preprocessor.transform_document(_text(row))
            if not tokens:
                continue
            conflicts_by_key.setdefault(" ".join(tokens), set()).add(label)
        conflict_keys = {key for key, labels in conflicts_by_key.items() if len(labels) > 1}
        if conflict_keys:
            filtered = []
            for position, row in enumerate(kept):
                if text_of[position] in conflict_keys:
                    log["dropped_conflict"] += 1
                    continue
                filtered.append(row)
            kept = filtered

    log["output_rows"] = len(kept)
    return kept, log
