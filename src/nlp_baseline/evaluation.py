"""Evaluation metrics suited to an imbalanced multi-class label set.

Accuracy alone hides the rare classes: with billing at ~42% of tickets, a model
that only ever predicts billing scores ~0.42 accuracy and 0.0 recall on the
other three labels.  Everything here is therefore reported per class plus
macro (unweighted) and weighted averages, with ``support`` shown so the reader
can see how much each per-class number is worth.

Definitions used (zero_division=0, i.e. a class that is never predicted gets
precision 0 rather than a crash):

    precision_k = TP / (TP + FP)
    recall_k    = TP / (TP + FN)
    F1_k        = 2PR / (P + R)
    macro       = mean over the labels that appear in y_true or y_pred
    weighted    = sum(support_k * metric_k) / sum(support_k)
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def _pairs(y_true: Sequence, y_pred: Sequence) -> List[Tuple[object, object]]:
    y_true, y_pred = list(y_true), list(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred have inconsistent lengths")
    if not y_true:
        raise ValueError("cannot evaluate on zero rows")
    return list(zip(y_true, y_pred))


def accuracy_score(y_true: Sequence, y_pred: Sequence) -> float:
    pairs = _pairs(y_true, y_pred)
    return sum(1 for true, pred in pairs if true == pred) / len(pairs)


def confusion_matrix(
    y_true: Sequence,
    y_pred: Sequence,
    labels: Optional[Sequence] = None,
) -> Tuple[List, List[List[int]]]:
    """Return ``(labels, matrix)`` where ``matrix[true][pred]`` is a count."""
    pairs = _pairs(y_true, y_pred)
    if labels is None:
        labels = sorted({label for pair in pairs for label in pair}, key=str)
    labels = list(labels)
    index_of = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for true, pred in pairs:
        if true in index_of and pred in index_of:
            matrix[index_of[true]][index_of[pred]] += 1
    return labels, matrix


def per_class_metrics(
    y_true: Sequence,
    y_pred: Sequence,
    labels: Optional[Sequence] = None,
) -> Dict[object, Dict[str, float]]:
    """Precision / recall / F1 / support for every label."""
    pairs = _pairs(y_true, y_pred)
    if labels is None:
        labels = sorted({label for pair in pairs for label in pair}, key=str)
    result: Dict[object, Dict[str, float]] = {}
    for label in labels:
        true_positive = sum(1 for true, pred in pairs if true == label and pred == label)
        false_positive = sum(1 for true, pred in pairs if true != label and pred == label)
        false_negative = sum(1 for true, pred in pairs if true == label and pred != label)
        support = sum(1 for true, _ in pairs if true == label)

        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "true_positives": true_positive,
            "false_positives": false_positive,
            "false_negatives": false_negative,
        }
    return result


def _averaged(metrics: Dict[object, Dict[str, float]], key: str, weighted: bool) -> float:
    if not metrics:
        return 0.0
    if not weighted:
        return sum(values[key] for values in metrics.values()) / len(metrics)
    total_support = sum(values["support"] for values in metrics.values())
    if total_support == 0:
        return 0.0
    return sum(values[key] * values["support"] for values in metrics.values()) / total_support


def macro_f1_score(y_true, y_pred, labels=None) -> float:
    return _averaged(per_class_metrics(y_true, y_pred, labels), "f1", weighted=False)


def weighted_f1_score(y_true, y_pred, labels=None) -> float:
    return _averaged(per_class_metrics(y_true, y_pred, labels), "f1", weighted=True)


def macro_precision_score(y_true, y_pred, labels=None) -> float:
    return _averaged(per_class_metrics(y_true, y_pred, labels), "precision", weighted=False)


def macro_recall_score(y_true, y_pred, labels=None) -> float:
    return _averaged(per_class_metrics(y_true, y_pred, labels), "recall", weighted=False)


def classification_report(
    y_true: Sequence,
    y_pred: Sequence,
    labels: Optional[Sequence] = None,
    digits: int = 3,
) -> str:
    """Text report with per-class rows, macro and weighted averages."""
    metrics = per_class_metrics(y_true, y_pred, labels)
    width = max([len("class")] + [len(str(label)) for label in metrics]) + 2

    header = (
        f"{'class':<{width}}{'precision':>10}{'recall':>9}{'f1':>9}{'support':>9}"
    )
    lines = [header, "-" * len(header)]
    for label, values in metrics.items():
        lines.append(
            f"{str(label):<{width}}"
            f"{values['precision']:>10.{digits}f}"
            f"{values['recall']:>9.{digits}f}"
            f"{values['f1']:>9.{digits}f}"
            f"{int(values['support']):>9d}"
        )
    lines.append("-" * len(header))

    total_support = int(sum(values["support"] for values in metrics.values()))
    accuracy = accuracy_score(y_true, y_pred)
    lines.append(
        f"{'accuracy':<{width}}{'':>10}{'':>9}{accuracy:>9.{digits}f}{total_support:>9d}"
    )
    lines.append(
        f"{'macro avg':<{width}}"
        f"{_averaged(metrics, 'precision', False):>10.{digits}f}"
        f"{_averaged(metrics, 'recall', False):>9.{digits}f}"
        f"{_averaged(metrics, 'f1', False):>9.{digits}f}"
        f"{total_support:>9d}"
    )
    lines.append(
        f"{'weighted avg':<{width}}"
        f"{_averaged(metrics, 'precision', True):>10.{digits}f}"
        f"{_averaged(metrics, 'recall', True):>9.{digits}f}"
        f"{_averaged(metrics, 'f1', True):>9.{digits}f}"
        f"{total_support:>9d}"
    )
    return "\n".join(lines)


def misclassified_examples(
    texts: Sequence[str],
    y_true: Sequence[str],
    y_pred: Sequence[str],
    probabilities: Optional[Sequence[Sequence[float]]] = None,
    classes: Optional[Sequence[str]] = None,
    max_examples: int = 10,
    min_confidence: float = 0.0,
) -> List[Dict[str, object]]:
    """Return wrongly predicted tickets, most confident mistakes first.

    Confident mistakes are the most informative errors: they point at label
    noise or genuinely ambiguous text, whereas a 0.34/0.33/0.33 near-tie is
    usually just an under-specified ticket.
    """
    texts, y_true, y_pred = list(texts), list(y_true), list(y_pred)
    if not (len(texts) == len(y_true) == len(y_pred)):
        raise ValueError("texts, y_true and y_pred must have equal length")
    if probabilities is not None and len(probabilities) != len(texts):
        raise ValueError("probabilities must align with texts")

    errors: List[Dict[str, object]] = []
    for index, (text, true, pred) in enumerate(zip(texts, y_true, y_pred)):
        if true == pred:
            continue
        row = probabilities[index] if probabilities is not None else None
        confidence = 0.0
        prob_map: Dict[str, float] = {}
        if row is not None and classes is not None:
            prob_map = {str(label): float(value) for label, value in zip(classes, row)}
            confidence = prob_map.get(str(pred), 0.0)
        if confidence < min_confidence:
            continue
        errors.append(
            {
                "index": index,
                "text": text,
                "true_label": true,
                "predicted_label": pred,
                "confidence": confidence,
                "probabilities": prob_map,
            }
        )
    errors.sort(key=lambda item: (-item["confidence"], item["index"]))
    return errors[:max_examples]


def _feature_importances(estimator) -> Tuple[List[str], List[List[float]]]:
    """Class-wise feature scores for NB (centred log-prob) or linear models."""
    classes = list(getattr(estimator, "classes_", []))
    if hasattr(estimator, "feature_log_prob_"):
        n_features = len(estimator.feature_log_prob_[0]) if estimator.feature_log_prob_ else 0
        means = [
            sum(estimator.feature_log_prob_[k][f] for k in range(len(classes))) / len(classes)
            for f in range(n_features)
        ]
        return classes, [
            [estimator.feature_log_prob_[k][f] - means[f] for f in range(n_features)]
            for k in range(len(classes))
        ]
    if hasattr(estimator, "weights_"):
        n_features = getattr(estimator, "n_features_", 0)
        return classes, [
            [estimator.weights_[k].get(f, 0.0) for f in range(n_features)]
            for k in range(len(classes))
        ]
    raise TypeError("estimator exposes neither feature_log_prob_ nor weights_")


def top_features_per_class(pipeline, n: int = 10) -> Dict[str, List[Tuple[str, float]]]:
    """Interpret the model: highest-weighted features per class.

    Requires a fitted ``Pipeline`` whose last transformer can name features
    (``get_feature_names_out``) and whose classifier is NB or linear.
    """
    names = pipeline.get_feature_names_out()
    estimator = pipeline.steps[-1][1]
    classes, importances = _feature_importances(estimator)
    result: Dict[str, List[Tuple[str, float]]] = {}
    for k, label in enumerate(classes):
        scored = [
            (names[f], importances[k][f])
            for f in range(min(len(names), len(importances[k])))
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        result[str(label)] = scored[:n]
    return result


def label_distribution(y: Iterable) -> Dict[str, int]:
    """Counts per label, sorted by descending frequency (used by the audit)."""
    counts: Dict[str, int] = {}
    for label in y:
        key = str(label)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
