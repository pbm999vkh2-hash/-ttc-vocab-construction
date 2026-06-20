from __future__ import annotations

from dataclasses import dataclass

from .data import LabeledSentence


@dataclass(frozen=True)
class Metrics:
    n: int
    precision: float
    recall: float
    f1: float
    accuracy: float
    tp: int
    fp: int
    fn: int
    exact: int

    def as_dict(self) -> dict:
        return {
            "n": self.n,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "accuracy": self.accuracy,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "exact": self.exact,
        }


def normalize_terms(terms: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for term in terms:
        clean = str(term).strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return tuple(out)


def evaluate(
    predictions: dict[int, list[str] | tuple[str, ...]],
    gold: list[LabeledSentence],
    skip_missing_annotations: bool = False,
) -> Metrics:
    tp = fp = fn = exact = 0
    evaluated = [item for item in gold if not (skip_missing_annotations and item.annotation_missing)]
    for item in evaluated:
        pred_set = set(normalize_terms(predictions.get(item.id, ())))
        gold_set = set(normalize_terms(item.gold_terms))
        tp += len(pred_set & gold_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)
        exact += int(pred_set == gold_set)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = exact / len(evaluated) if evaluated else 0.0
    return Metrics(len(evaluated), precision, recall, f1, accuracy, tp, fp, fn, exact)
