from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from .expert_rules import ExpertRules
from .metrics import normalize_terms
from .tree import TermForest, bfs_terms, conflict_groups


@dataclass(frozen=True)
class DecoderConfig:
    action_values: Mapping[str, float]
    node_weights: Mapping[str, float]
    alpha: float
    beta: float


DEFAULT_DECODER_CONFIG = DecoderConfig(
    action_values={"KEEP": 1.0, "DEFER": 0.5, "DELETE": 0.0},
    node_weights={
        "domain_agent": 1.0,
        "context_agent": 1.0,
        "pedagogy_agent": 1.0,
    },
    alpha=1.0,
    beta=1.0,
)


@dataclass(frozen=True)
class CandidateEvidence:
    term: str
    start: int
    end: int
    node_score: float
    boundary_score: float
    expert_score: float
    total_score: float
    node_actions: dict[str, str]
    expert_features: dict[str, float]
    eligible: bool
    boundary_wins: int
    document_frequency: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DecodeResult:
    terms: list[str]
    evidence: list[CandidateEvidence]


def node_evidence(
    term: str,
    judgments: Mapping[str, Mapping[str, str]],
    node_weights: Mapping[str, float],
    action_values: Mapping[str, float],
) -> tuple[float, dict[str, str]]:
    actions: dict[str, str] = {}
    score = 0.0
    for agent, weight in node_weights.items():
        action = str(judgments.get(agent, {}).get(term, "DEFER")).upper()
        if action not in action_values:
            action = "DEFER"
        actions[agent] = action
        score += float(weight) * float(action_values[action])
    return score, actions


def boundary_win_counts(
    boundary_output: Mapping[str, Any],
    forest: TermForest,
) -> dict[str, int]:
    valid_groups = {
        str(group["group_id"]): set(group["candidates"])
        for group in conflict_groups(forest)
    }
    counts: dict[str, int] = {}
    for row in boundary_output.get("results", []):
        try:
            row_id = int(row.get("id"))
        except (TypeError, ValueError):
            continue
        if row_id != forest.sentence_id:
            continue
        for group in row.get("groups", []):
            group_id = group.get("group_id")
            winner = group.get("winner")
            if (
                isinstance(group_id, str)
                and isinstance(winner, str)
                and winner in valid_groups.get(group_id, set())
            ):
                counts[winner] = counts.get(winner, 0) + 1
    return counts


def score_candidates(
    forest: TermForest,
    judgments: Mapping[str, Mapping[str, str]],
    boundary_output: Mapping[str, Any],
    expert_rules: ExpertRules | None = None,
    candidate_document_frequency: Mapping[str, int] | None = None,
    generated_candidates: set[str] | None = None,
    decoder_config: DecoderConfig = DEFAULT_DECODER_CONFIG,
) -> list[CandidateEvidence]:
    document_frequencies = candidate_document_frequency or {}
    generated_candidates = generated_candidates or set()
    boundary_wins = boundary_win_counts(boundary_output, forest)

    evidence: list[CandidateEvidence] = []
    for term in bfs_terms(forest):
        node = forest.nodes[term]
        node_score, actions = node_evidence(
            term,
            judgments,
            decoder_config.node_weights,
            decoder_config.action_values,
        )
        win_count = boundary_wins.get(term, 0)
        boundary_score = float(win_count)
        document_frequency = int(document_frequencies.get(term, 0))
        keep_votes = sum(action == "KEEP" for action in actions.values())
        if expert_rules is None:
            eligible, expert_score, expert_features = True, 0.0, {}
        else:
            rule_evidence = expert_rules.evaluate(
                term=term,
                keep_votes=keep_votes,
                document_frequency=document_frequency,
                generated_candidate=term in generated_candidates,
            )
            eligible = rule_evidence.eligible
            expert_score = rule_evidence.score
            expert_features = rule_evidence.features
        total_score = (
            node_score
            + decoder_config.alpha * boundary_score
            + decoder_config.beta * expert_score
        )
        evidence.append(
            CandidateEvidence(
                term=term,
                start=node.start,
                end=node.end,
                node_score=node_score,
                boundary_score=boundary_score,
                expert_score=expert_score,
                total_score=total_score,
                node_actions=actions,
                expert_features=expert_features,
                eligible=eligible,
                boundary_wins=win_count,
                document_frequency=document_frequency,
            )
        )
    return evidence


def maximum_weight_non_overlapping(evidence: list[CandidateEvidence]) -> set[str]:
    intervals = sorted(
        (item for item in evidence if item.eligible and item.total_score > 0),
        key=lambda item: (item.end, item.start, item.term),
    )
    ends = [item.end for item in intervals]
    previous = [
        bisect_right(ends, interval.start, hi=index) - 1
        for index, interval in enumerate(intervals)
    ]
    dp = [0.0] * (len(intervals) + 1)

    for index, interval in enumerate(intervals, start=1):
        include_score = interval.total_score + dp[previous[index - 1] + 1]
        dp[index] = max(dp[index - 1], include_score)

    selected: set[str] = set()
    index = len(intervals)
    while index > 0:
        interval = intervals[index - 1]
        include_score = interval.total_score + dp[previous[index - 1] + 1]
        if include_score > dp[index - 1]:
            selected.add(interval.term)
            index = previous[index - 1] + 1
        else:
            index -= 1
    return selected


def decode_ttc(
    forest: TermForest,
    judgments: Mapping[str, Mapping[str, str]],
    boundary_output: Mapping[str, Any],
    expert_rules: ExpertRules | None = None,
    candidate_document_frequency: Mapping[str, int] | None = None,
    generated_candidates: set[str] | None = None,
    decoder_config: DecoderConfig = DEFAULT_DECODER_CONFIG,
) -> DecodeResult:
    evidence = score_candidates(
        forest=forest,
        judgments=judgments,
        boundary_output=boundary_output,
        expert_rules=expert_rules,
        candidate_document_frequency=candidate_document_frequency,
        generated_candidates=generated_candidates,
        decoder_config=decoder_config,
    )
    selected = maximum_weight_non_overlapping(evidence)
    terms = list(normalize_terms([term for term in bfs_terms(forest) if term in selected]))
    return DecodeResult(terms=terms, evidence=evidence)


def load_decoder_config(path: Path | None) -> DecoderConfig:
    if path is None:
        return DEFAULT_DECODER_CONFIG
    raw = json.loads(path.read_text(encoding="utf-8"))
    action_values = dict(DEFAULT_DECODER_CONFIG.action_values)
    action_values.update(
        {
            str(action).upper(): float(value)
            for action, value in raw.get("action_values", {}).items()
        }
    )
    node_weights = dict(DEFAULT_DECODER_CONFIG.node_weights)
    node_weights.update(
        {
            str(agent): float(weight)
            for agent, weight in raw.get("node_weights", {}).items()
        }
    )
    return DecoderConfig(
        action_values=action_values,
        node_weights=node_weights,
        alpha=float(raw.get("alpha", 1.0)),
        beta=float(raw.get("beta", 1.0)),
    )
