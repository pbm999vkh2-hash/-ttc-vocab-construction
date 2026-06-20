#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ttc.data import build_aligned_sets


def main() -> None:
    parser = argparse.ArgumentParser(description="Build TTC labeled evaluation files from expert annotations.")
    parser.add_argument(
        "--annotator-a",
        type=Path,
        default=Path("data/annotations/annotator_a.jsonl"),
    )
    parser.add_argument(
        "--annotator-b",
        type=Path,
        default=Path("data/annotations/annotator_b.jsonl"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    summary = build_aligned_sets(args.annotator_a, args.annotator_b, args.out_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
