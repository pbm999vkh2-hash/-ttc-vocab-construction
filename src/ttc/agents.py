from __future__ import annotations

from pathlib import Path


PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts" / "ttc"


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8").strip()


AGENT_SYSTEMS = {
    "domain_agent": load_prompt("domain_agent.txt"),
    "context_agent": load_prompt("context_agent.txt"),
    "pedagogy_agent": load_prompt("pedagogy_agent.txt"),
    "boundary_agent": load_prompt("boundary_agent.txt"),
}

FINAL_JUDGE_SYSTEM = load_prompt("final_judge.txt")
