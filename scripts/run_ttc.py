#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ttc.data import LabeledSentence, load_labeled_jsonl, write_jsonl
from ttc.candidates import generate_candidates
from ttc.env import load_dotenv
from ttc.metrics import evaluate
from ttc.decode import load_decoder_config
from ttc.expert_rules import load_expert_rules
from ttc.pipeline import decode_trace_row, run_ttc_batch


def batch_chunks(items: list[LabeledSentence], size: int) -> list[list[LabeledSentence]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def load_candidate_resource(
    path: Path,
) -> tuple[dict[int, list[str]], dict[int, dict[str, Any]], dict[str, int]]:
    candidates: dict[int, list[str]] = {}
    records: dict[int, dict[str, Any]] = {}
    candidate_document_frequency: Counter[str] = Counter()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            sentence_id = int(row["id"])
            row_candidates = [term for term in row.get("candidates", []) if isinstance(term, str)]
            candidates[sentence_id] = row_candidates
            records[sentence_id] = row
            candidate_document_frequency.update(set(row_candidates))
    return candidates, records, dict(candidate_document_frequency)


def read_existing(path: Path) -> dict[int, dict[str, Any]]:
    existing: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return existing
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    print(f"warning: skipping malformed trace line {line_number} in {path}", file=sys.stderr)
                    continue
                existing[int(row["id"])] = row
    return existing


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run TTC candidate generation, term-tree agents, and decoding."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--candidates",
        type=Path,
        help="Optional JSONL records with id, text, and a candidates list.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--agent-traces", type=Path)
    parser.add_argument("--model", type=str, default="deepseek-v4-pro")
    parser.add_argument("--candidate-model", type=str)
    parser.add_argument(
        "--candidate-prompt",
        type=Path,
        default=Path("prompts/ttc/candidate_generation.txt"),
    )
    parser.add_argument("--candidate-batch-size", type=int, default=10)
    parser.add_argument("--candidate-workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--batch-workers", type=int, default=2)
    parser.add_argument("--agent-workers", type=int, default=4)
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample-size", type=int, default=0)
    parser.add_argument("--sample-seed", type=int, default=13)
    parser.add_argument("--expert-rules", type=Path, default=Path("configs/expert_rules.json"))
    parser.add_argument("--decoder-config", type=Path, default=Path("configs/decoder.json"))
    parser.add_argument("--skip-missing-annotations", action="store_true")
    args = parser.parse_args()

    load_dotenv(Path(".env"))
    sentences = load_labeled_jsonl(args.dataset)
    sampled_ids: list[int] = []
    if args.sample_size:
        rng = random.Random(args.sample_seed)
        sample_size = min(args.sample_size, len(sentences))
        sentences = sorted(rng.sample(sentences, sample_size), key=lambda item: item.source_index)
        sampled_ids = [item.id for item in sentences]
    if args.limit:
        sentences = sentences[: args.limit]
        sampled_ids = [item.id for item in sentences]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = args.candidates or args.out_dir / "candidates.jsonl"
    if args.candidates is None:
        generate_candidates(
            sentences,
            candidate_path,
            model=args.candidate_model or args.model,
            prompt_path=args.candidate_prompt,
            batch_size=args.candidate_batch_size,
            workers=args.candidate_workers,
            resume=True,
        )

    (
        candidates_by_id,
        candidate_records,
        candidate_document_frequency,
    ) = load_candidate_resource(candidate_path)
    expert_rules = load_expert_rules(args.expert_rules)
    decoder_config = load_decoder_config(args.decoder_config)

    response_path = args.out_dir / f"{args.dataset.stem}_{args.model}_ttc_responses.jsonl"
    prediction_path = args.out_dir / f"{args.dataset.stem}_{args.model}_ttc_predictions.jsonl"
    summary_path = args.out_dir / f"{args.dataset.stem}_{args.model}_ttc_summary.json"

    existing = read_existing(args.agent_traces) if args.agent_traces else read_existing(response_path)
    remaining = [] if args.agent_traces else [item for item in sentences if item.id in candidates_by_id and item.id not in existing]

    if remaining:
        with response_path.open("a", encoding="utf-8") as f:
            with ThreadPoolExecutor(max_workers=args.batch_workers) as executor:
                futures = {
                    executor.submit(
                        run_ttc_batch,
                        batch,
                        candidates_by_id,
                        args.model,
                        args.agent_workers,
                        args.max_rounds,
                        expert_rules,
                        candidate_records,
                        candidate_document_frequency,
                        decoder_config,
                    ): batch
                    for batch in batch_chunks(remaining, args.batch_size)
                }
                for future in as_completed(futures):
                    for row in future.result():
                        existing[int(row["id"])] = row
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        f.flush()
                        print(f"done id={row['id']} terms={row.get('final_terms', [])}")

    predictions = {
        sentence_id: decode_trace_row(
            row,
            expert_rules=expert_rules,
            candidate_record=candidate_records.get(sentence_id),
            candidate_document_frequency=candidate_document_frequency,
            decoder_config=decoder_config,
        )
        for sentence_id, row in existing.items()
    }
    metrics = evaluate(predictions, sentences, skip_missing_annotations=args.skip_missing_annotations)
    write_jsonl(
        prediction_path,
        (
            {
                "id": item.id,
                "text": item.text,
                "prediction": predictions.get(item.id, []),
                "gold_terms": list(item.gold_terms),
                "annotation_missing": item.annotation_missing,
            }
            for item in sentences
        ),
    )
    summary = {
        "dataset": str(args.dataset),
        "candidates": str(candidate_path),
        "candidate_model": args.candidate_model or args.model,
        "candidate_prompt": str(args.candidate_prompt),
        "model": args.model,
        "batch_size": args.batch_size,
        "batch_workers": args.batch_workers,
        "agent_workers": args.agent_workers,
        "max_rounds": args.max_rounds,
        "sample_size": args.sample_size,
        "sample_seed": args.sample_seed if args.sample_size else None,
        "sampled_ids": sampled_ids,
        "expert_rules": str(args.expert_rules) if args.expert_rules else None,
        "decoder_config": str(args.decoder_config),
        "agent_traces": str(args.agent_traces) if args.agent_traces else None,
        "response_path": str(response_path),
        "prediction_path": str(prediction_path),
        "metrics": metrics.as_dict(),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
