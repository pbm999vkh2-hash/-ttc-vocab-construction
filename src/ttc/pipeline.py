from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from .data import LabeledSentence
from .llm import DeepSeekClient, DeepSeekConfig

from .agents import AGENT_SYSTEMS, FINAL_JUDGE_SYSTEM
from .decode import DEFAULT_DECODER_CONFIG, DecoderConfig, decode_ttc
from .expert_rules import ExpertRules
from .tree import TermForest, build_term_forest, serialize_forest


def call_json(client: DeepSeekClient, system: str, payload: dict[str, Any]) -> dict[str, Any]:
    return client.chat_json(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
    )


def sentence_payload(
    batch: list[LabeledSentence],
    forests: dict[int, TermForest],
    feedback: dict[str, str] | None = None,
    expert_rules: ExpertRules | None = None,
) -> dict[str, Any]:
    return {
        "feedback": feedback or {},
        "expert_guidance": expert_rules.agent_guidance() if expert_rules else {},
        "sentences": [
            {
                "id": item.id,
                "sentence": item.text,
                "term_tree": serialize_forest(forests[item.id]),
                "bfs_order": serialize_forest(forests[item.id])["bfs_levels"],
            }
            for item in batch
        ],
    }


def compact_judgments(agent_output: dict[str, Any]) -> dict[int, dict[str, str]]:
    out: dict[int, dict[str, str]] = {}
    for row in agent_output.get("results", []):
        sentence_id = int(row["id"])
        judgments = row.get("judgments", {})
        out[sentence_id] = {
            str(term): str(action).upper()
            for term, action in judgments.items()
            if str(action).upper() in {"KEEP", "DELETE", "DEFER"}
        }
    return out


def run_agents_once(
    batch: list[LabeledSentence],
    forests: dict[int, TermForest],
    model: str,
    agent_workers: int,
    feedback: dict[str, str] | None = None,
    expert_rules: ExpertRules | None = None,
) -> dict[str, dict[str, Any]]:
    payload = sentence_payload(
        batch,
        forests,
        feedback=feedback,
        expert_rules=expert_rules,
    )
    outputs: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=agent_workers) as executor:
        futures = {
            executor.submit(
                call_json,
                DeepSeekClient(DeepSeekConfig(model=model, timeout=120, max_tokens=8192)),
                system,
                payload,
            ): agent_name
            for agent_name, system in AGENT_SYSTEMS.items()
        }
        for future in as_completed(futures):
            agent_name = futures[future]
            outputs[agent_name] = future.result()
    return outputs


def judge_agents(
    batch: list[LabeledSentence],
    forests: dict[int, TermForest],
    agent_outputs: dict[str, dict[str, Any]],
    model: str,
) -> dict[str, Any]:
    payload = {
        "sentences": [
            {
                "id": item.id,
                "sentence": item.text,
                "term_tree": serialize_forest(forests[item.id]),
            }
            for item in batch
        ],
        "agent_outputs": agent_outputs,
    }
    return call_json(
        DeepSeekClient(DeepSeekConfig(model=model, timeout=120, max_tokens=4096)),
        FINAL_JUDGE_SYSTEM,
        payload,
    )


def decode_batch(
    batch: list[LabeledSentence],
    forests: dict[int, TermForest],
    agent_outputs: dict[str, dict[str, Any]],
    expert_rules: ExpertRules | None = None,
    candidate_records: dict[int, dict[str, Any]] | None = None,
    candidate_document_frequency: dict[str, int] | None = None,
    decoder_config: DecoderConfig = DEFAULT_DECODER_CONFIG,
) -> list[dict[str, Any]]:
    node_judgments_by_agent = {
        agent: compact_judgments(output)
        for agent, output in agent_outputs.items()
        if agent in {"domain_agent", "context_agent", "pedagogy_agent"}
    }
    outputs: list[dict[str, Any]] = []
    boundary_output = agent_outputs.get("boundary_agent", {})
    candidate_records = candidate_records or {}
    candidate_document_frequency = candidate_document_frequency or {}
    for item in batch:
        judgments = {
            agent: by_sentence.get(item.id, {})
            for agent, by_sentence in node_judgments_by_agent.items()
        }
        decode_result = decode_ttc(
            forests[item.id],
            judgments,
            boundary_output,
            expert_rules=expert_rules,
            candidate_document_frequency=candidate_document_frequency,
            generated_candidates={
                str(term)
                for term in candidate_records.get(item.id, {}).get("candidates", [])
                if isinstance(term, str)
            },
            decoder_config=decoder_config,
        )
        outputs.append(
            {
                "id": item.id,
                "text": item.text,
                "term_tree": serialize_forest(forests[item.id]),
                "agent_outputs": agent_outputs,
                "decoder_evidence": [evidence.as_dict() for evidence in decode_result.evidence],
                "final_terms": decode_result.terms,
                "expert_rules": expert_rules.name if expert_rules else None,
            }
        )
    return outputs


def trace_candidates(row: dict[str, Any]) -> list[str]:
    nodes = row.get("term_tree", {}).get("nodes", [])
    return [
        str(node["term"])
        for node in nodes
        if isinstance(node, dict) and isinstance(node.get("term"), str)
    ]


def decode_trace_row(
    row: dict[str, Any],
    expert_rules: ExpertRules | None = None,
    candidate_record: dict[str, Any] | None = None,
    candidate_document_frequency: dict[str, int] | None = None,
    decoder_config: DecoderConfig = DEFAULT_DECODER_CONFIG,
) -> list[str]:
    sentence_id = int(row["id"])
    agent_outputs = row.get("agent_outputs", {})
    if not agent_outputs:
        return [str(term) for term in row.get("final_terms", []) if isinstance(term, str)]
    forest = build_term_forest(sentence_id, str(row["text"]), trace_candidates(row))
    judgments = {
        agent: compact_judgments(agent_outputs.get(agent, {})).get(sentence_id, {})
        for agent in ("domain_agent", "context_agent", "pedagogy_agent")
    }
    return decode_ttc(
        forest,
        judgments,
        agent_outputs.get("boundary_agent", {}),
        expert_rules=expert_rules,
        candidate_document_frequency=candidate_document_frequency or {},
        generated_candidates={
            str(term)
            for term in (candidate_record or {}).get("candidates", [])
            if isinstance(term, str)
        },
        decoder_config=decoder_config,
    ).terms


def run_ttc_batch(
    batch: list[LabeledSentence],
    candidates_by_id: dict[int, list[str]],
    model: str,
    agent_workers: int,
    max_rounds: int,
    expert_rules: ExpertRules | None = None,
    candidate_records: dict[int, dict[str, Any]] | None = None,
    candidate_document_frequency: dict[str, int] | None = None,
    decoder_config: DecoderConfig = DEFAULT_DECODER_CONFIG,
) -> list[dict[str, Any]]:
    forests = {
        item.id: build_term_forest(item.id, item.text, candidates_by_id.get(item.id, []))
        for item in batch
    }
    feedback: dict[str, str] = {}
    judge_output: dict[str, Any] = {}
    agent_outputs: dict[str, dict[str, Any]] = {}
    for _ in range(max(max_rounds, 1)):
        agent_outputs = run_agents_once(
            batch,
            forests,
            model,
            agent_workers,
            feedback=feedback,
            expert_rules=expert_rules,
        )
        judge_output = judge_agents(batch, forests, agent_outputs, model)
        if judge_output.get("satisfied") is True:
            break
        raw_feedback = judge_output.get("feedback", {})
        feedback = {
            agent: str(message)
            for agent, message in raw_feedback.items()
            if agent in AGENT_SYSTEMS and str(message).strip()
        }
        if not feedback:
            break
    decoded = decode_batch(
        batch,
        forests,
        agent_outputs,
        expert_rules=expert_rules,
        candidate_records=candidate_records,
        candidate_document_frequency=candidate_document_frequency,
        decoder_config=decoder_config,
    )
    for row in decoded:
        row["judge_review"] = judge_output
    return decoded
