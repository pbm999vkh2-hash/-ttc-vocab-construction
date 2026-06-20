from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class ExpertRuleEvidence:
    eligible: bool
    score: float
    features: dict[str, float]


@dataclass(frozen=True)
class ExpertRules:
    """Fixed human-written eligibility and scoring rules for TTC decoding."""

    name: str
    candidate_min_document_frequency: int
    candidate_max_length: int
    foundational_max_length: int
    foundational_min_keep_votes: int
    generic_min_document_frequency: int
    technical_min_length: int
    technical_max_length: int
    rule_min_keep_votes: int
    allow_rule_only_candidates: bool
    recurring_candidate_weight: float
    recurring_foundational_weight: float
    foundational_weight: float
    technical_pattern_weight: float
    recurring_generic_penalty: float
    generic_penalty: float
    length_penalty: float
    exclusion_penalty: float
    malformed_penalty: float
    foundational_terms: frozenset[str]
    generic_terms: frozenset[str]
    technical_markers: frozenset[str]
    technical_suffixes: frozenset[str]
    descriptive_suffixes: frozenset[str]
    exclusion_terms: frozenset[str]
    malformed_fragments: frozenset[str]
    boundary_guidance: tuple[str, ...]
    boundary_examples: tuple[Mapping[str, Any], ...]

    def evaluate(
        self,
        term: str,
        keep_votes: int,
        document_frequency: int,
        generated_candidate: bool,
    ) -> ExpertRuleEvidence:
        excluded = self.is_excluded(term)
        malformed = self.is_malformed(term)
        recurring_candidate_supported = (
            generated_candidate
            and document_frequency >= self.candidate_min_document_frequency
            and len(term) <= self.candidate_max_length
            and not excluded
            and not malformed
        )
        foundational = term in self.foundational_terms
        foundational_supported = (
            foundational
            and len(term) <= self.foundational_max_length
            and not excluded
            and not malformed
            and (
                document_frequency >= self.generic_min_document_frequency
                if term in self.generic_terms
                else keep_votes >= self.foundational_min_keep_votes
            )
        )
        technical_pattern = self.matches_technical_pattern(term)
        rule_supported = (
            self.allow_rule_only_candidates
            and technical_pattern
            and keep_votes >= self.rule_min_keep_votes
        )
        eligible = (
            recurring_candidate_supported
            or foundational_supported
            or rule_supported
        )

        features = {
            "recurring_candidate_support": float(recurring_candidate_supported),
            "recurring_foundational_term": float(
                recurring_candidate_supported and foundational
            ),
            "foundational_vocabulary": float(
                foundational and not recurring_candidate_supported
            ),
            "technical_naming_pattern": float(technical_pattern),
            "generic_recurring_candidate": float(
                recurring_candidate_supported and term in self.generic_terms
            ),
            "generic_term": float(
                not recurring_candidate_supported and term in self.generic_terms
            ),
            "exclusion": float(excluded),
            "malformed_span": float(malformed),
            "excess_length": float(max(0, len(term) - 6)),
        }
        score = (
            self.recurring_candidate_weight
            * features["recurring_candidate_support"]
            + self.recurring_foundational_weight
            * features["recurring_foundational_term"]
            + self.foundational_weight * features["foundational_vocabulary"]
            + self.technical_pattern_weight * features["technical_naming_pattern"]
            + self.recurring_generic_penalty
            * features["generic_recurring_candidate"]
            + self.generic_penalty * features["generic_term"]
            - self.length_penalty * features["excess_length"]
            + self.exclusion_penalty * features["exclusion"]
            + self.malformed_penalty * features["malformed_span"]
        )
        return ExpertRuleEvidence(eligible=eligible, score=score, features=features)

    def matches_technical_pattern(self, term: str) -> bool:
        if self.is_excluded(term) or self.is_malformed(term):
            return False
        if len(term) < self.technical_min_length or len(term) > self.technical_max_length:
            return False
        if any(term.endswith(suffix) for suffix in self.descriptive_suffixes):
            return False
        return any(marker in term for marker in self.technical_markers) or any(
            term.endswith(suffix) for suffix in self.technical_suffixes
        )

    def is_excluded(self, term: str) -> bool:
        return term in self.exclusion_terms

    def is_malformed(self, term: str) -> bool:
        return any(fragment in term for fragment in self.malformed_fragments)

    def agent_guidance(self) -> dict[str, Any]:
        return {
            "principles": list(self.boundary_guidance),
            "examples": [dict(example) for example in self.boundary_examples],
        }


def expert_rules_from_dict(raw: Mapping[str, Any]) -> ExpertRules:
    eligibility = raw.get("eligibility", {})
    weights = raw.get("weights", {})
    if not isinstance(eligibility, Mapping):
        eligibility = {}
    if not isinstance(weights, Mapping):
        weights = {}
    return ExpertRules(
        name=str(raw["name"]),
        candidate_min_document_frequency=int(
            eligibility["candidate_min_document_frequency"]
        ),
        candidate_max_length=int(eligibility["candidate_max_length"]),
        foundational_max_length=int(eligibility["foundational_max_length"]),
        foundational_min_keep_votes=int(eligibility["foundational_min_keep_votes"]),
        generic_min_document_frequency=int(eligibility["generic_min_document_frequency"]),
        technical_min_length=int(eligibility["technical_min_length"]),
        technical_max_length=int(eligibility["technical_max_length"]),
        rule_min_keep_votes=int(eligibility["rule_min_keep_votes"]),
        allow_rule_only_candidates=bool(eligibility["allow_rule_only_candidates"]),
        recurring_candidate_weight=float(weights["recurring_candidate_support"]),
        recurring_foundational_weight=float(weights["recurring_foundational_term"]),
        foundational_weight=float(weights["foundational_vocabulary"]),
        technical_pattern_weight=float(weights["technical_naming_pattern"]),
        recurring_generic_penalty=float(weights["generic_recurring_candidate"]),
        generic_penalty=float(weights["generic_term"]),
        length_penalty=float(weights["excess_length"]),
        exclusion_penalty=float(weights["exclusion"]),
        malformed_penalty=float(weights["malformed_span"]),
        foundational_terms=frozenset(str(item) for item in raw["foundational_terms"]),
        generic_terms=frozenset(str(item) for item in raw["generic_terms"]),
        technical_markers=frozenset(str(item) for item in raw["technical_markers"]),
        technical_suffixes=frozenset(str(item) for item in raw["technical_suffixes"]),
        descriptive_suffixes=frozenset(str(item) for item in raw["descriptive_suffixes"]),
        exclusion_terms=frozenset(str(item) for item in raw["exclusion_terms"]),
        malformed_fragments=frozenset(str(item) for item in raw["malformed_fragments"]),
        boundary_guidance=tuple(str(item) for item in raw["boundary_guidance"]),
        boundary_examples=tuple(
            example
            for example in raw["boundary_examples"]
            if isinstance(example, Mapping)
        ),
    )


def load_expert_rules(path: Path | None) -> ExpertRules | None:
    if path is None:
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return expert_rules_from_dict(raw)
