from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class LabeledSentence:
    source: str
    source_index: int
    id: int
    text: str
    gold_terms: tuple[str, ...]
    gold_spans: tuple[dict, ...]
    annotation_missing: bool = False


def sentence_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def terms_from_labels(text: str, labels: list[list]) -> tuple[tuple[str, ...], tuple[dict, ...]]:
    terms: list[str] = []
    spans: list[dict] = []
    for label in labels or []:
        if len(label) < 2:
            continue
        start, end = int(label[0]), int(label[1])
        if start < 0 or end > len(text) or start >= end:
            continue
        term = text[start:end]
        spans.append({"start": start, "end": end, "term": term})
        if term not in terms:
            terms.append(term)
    return tuple(terms), tuple(spans)


def load_annotation(path: Path, source: str) -> dict[int, LabeledSentence]:
    rows = read_jsonl(path)
    out: dict[int, LabeledSentence] = {}
    for idx, row in enumerate(rows, start=1):
        terms, spans = terms_from_labels(row["text"], row.get("label", []))
        out[int(row["id"])] = LabeledSentence(
            source=source,
            source_index=idx,
            id=int(row["id"]),
            text=row["text"],
            gold_terms=terms,
            gold_spans=spans,
            annotation_missing=False,
        )
    return out


def as_record(item: LabeledSentence) -> dict:
    return {
        "source": item.source,
        "source_index": item.source_index,
        "id": item.id,
        "text": item.text,
        "sentence_sha256": sentence_hash(item.text),
        "gold_terms": list(item.gold_terms),
        "gold_spans": list(item.gold_spans),
        "gold_terms_json": json.dumps(list(item.gold_terms), ensure_ascii=False),
        "gold_spans_json": json.dumps(list(item.gold_spans), ensure_ascii=False),
        "annotation_missing": item.annotation_missing,
    }


def build_aligned_sets(
    annotator_a_path: Path,
    annotator_b_path: Path,
    out_dir: Path,
    legacy_max_id: int = 500,
) -> dict:
    annotator_a = load_annotation(annotator_a_path, "annotator_a")
    annotator_b = load_annotation(annotator_b_path, "annotator_b")

    annotator_a_ids = set(annotator_a)
    annotator_b_ids = set(annotator_b)
    common_ids = sorted(annotator_a_ids & annotator_b_ids)
    mismatches = [
        sentence_id
        for sentence_id in common_ids
        if annotator_a[sentence_id].text != annotator_b[sentence_id].text
    ]
    if mismatches:
        raise ValueError(f"Text mismatch for shared ids: {mismatches[:10]}")

    evaluation_ids = sorted(i for i in annotator_a if i <= legacy_max_id)
    evaluation_common_ids = sorted(i for i in evaluation_ids if i in annotator_b)

    annotator_b_on_a_ids: list[LabeledSentence] = []
    for sentence_id in evaluation_ids:
        if sentence_id in annotator_b:
            annotator_b_on_a_ids.append(annotator_b[sentence_id])
        else:
            annotator_b_on_a_ids.append(
                LabeledSentence(
                    source="annotator_b",
                    source_index=annotator_a[sentence_id].source_index,
                    id=sentence_id,
                    text=annotator_a[sentence_id].text,
                    gold_terms=(),
                    gold_spans=(),
                    annotation_missing=True,
                )
            )

    sets = {
        "annotator_a_all": [annotator_a[i] for i in sorted(annotator_a)],
        "annotator_b_common": [annotator_b[i] for i in common_ids],
        "annotator_a_common": [annotator_a[i] for i in common_ids],
        "annotator_a_evaluation": [annotator_a[i] for i in evaluation_ids],
        "annotator_b_evaluation": annotator_b_on_a_ids,
        "annotator_b_evaluation_common": [
            annotator_b[i] for i in evaluation_common_ids
        ],
        "annotator_a_evaluation_common": [
            annotator_a[i] for i in evaluation_common_ids
        ],
    }

    summary = {
        "annotator_a_rows": len(annotator_a),
        "annotator_b_rows": len(annotator_b),
        "common_rows": len(common_ids),
        "annotator_a_only_ids": sorted(annotator_a_ids - annotator_b_ids),
        "annotator_b_only_ids": sorted(annotator_b_ids - annotator_a_ids),
        "evaluation_max_id": legacy_max_id,
        "annotator_a_evaluation_rows": len(evaluation_ids),
        "evaluation_common_rows": len(evaluation_common_ids),
        "annotator_b_missing_evaluation_ids": [
            i for i in evaluation_ids if i not in annotator_b
        ],
        "sets": {},
    }

    for name, items in sets.items():
        path = out_dir / f"{name}.jsonl"
        write_jsonl(path, (as_record(item) for item in items))
        summary["sets"][name] = {
            "path": str(path),
            "rows": len(items),
            "terms": sum(len(item.gold_terms) for item in items),
            "empty_label_rows": sum(1 for item in items if not item.gold_terms),
            "missing_annotation_rows": sum(1 for item in items if item.annotation_missing),
        }

    summary_path = out_dir / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def load_labeled_jsonl(path: Path) -> list[LabeledSentence]:
    rows = read_jsonl(path)
    items: list[LabeledSentence] = []
    for idx, row in enumerate(rows, start=1):
        items.append(
            LabeledSentence(
                source=row.get("source", path.stem),
                source_index=int(row.get("source_index", idx)),
                id=int(row["id"]),
                text=row["text"],
                gold_terms=tuple(row.get("gold_terms", [])),
                gold_spans=tuple(row.get("gold_spans", [])),
                annotation_missing=bool(row.get("annotation_missing", False)),
            )
        )
    return items
