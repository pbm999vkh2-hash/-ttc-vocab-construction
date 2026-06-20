from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .data import LabeledSentence
from .llm import DeepSeekClient, DeepSeekConfig
from .metrics import normalize_terms


def batch_chunks(
    items: list[LabeledSentence],
    size: int,
) -> list[list[LabeledSentence]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def valid_terms(sentence: str, values: object) -> list[str]:
    if not isinstance(values, list):
        return []
    return list(
        normalize_terms(
            [
                str(value)
                for value in values
                if isinstance(value, str) and value in sentence
            ]
        )
    )


def load_candidate_records(path: Path) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            records[int(row["id"])] = row
    return records


def generate_candidate_batch(
    batch: list[LabeledSentence],
    model: str,
    prompt: str,
) -> list[dict[str, Any]]:
    client = DeepSeekClient(
        DeepSeekConfig(model=model, timeout=120, max_tokens=8192)
    )
    payload = {
        "sentences": [
            {"id": item.id, "sentence": item.text}
            for item in batch
        ]
    }
    response = client.chat_json(
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
    )

    by_id = {item.id: item for item in batch}
    output: list[dict[str, Any]] = []
    for row in response.get("results", []):
        sentence_id = int(row["id"])
        if sentence_id not in by_id:
            continue
        item = by_id[sentence_id]
        output.append(
            {
                "id": item.id,
                "text": item.text,
                "candidates": valid_terms(item.text, row.get("candidates", [])),
            }
        )

    returned = {row["id"] for row in output}
    missing = [item.id for item in batch if item.id not in returned]
    if missing:
        raise RuntimeError(f"Candidate generator omitted sentence ids: {missing}")
    return output


def generate_candidates(
    sentences: list[LabeledSentence],
    output_path: Path,
    model: str,
    prompt_path: Path,
    batch_size: int = 10,
    workers: int = 2,
    resume: bool = True,
) -> dict[int, dict[str, Any]]:
    prompt = prompt_path.read_text(encoding="utf-8").strip()
    existing = load_candidate_records(output_path) if resume else {}
    remaining = [item for item in sentences if item.id not in existing]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if resume else "w"
    with output_path.open(mode, encoding="utf-8") as handle:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    generate_candidate_batch,
                    batch,
                    model,
                    prompt,
                ): batch
                for batch in batch_chunks(remaining, batch_size)
            }
            for future in as_completed(futures):
                for row in future.result():
                    existing[int(row["id"])] = row
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    print(
                        f"generated id={row['id']} "
                        f"candidates={len(row['candidates'])}"
                    )
    return existing
