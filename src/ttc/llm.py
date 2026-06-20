from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any

from openai import OpenAI


@dataclass(frozen=True)
class DeepSeekConfig:
    model: str = "deepseek-v4-pro"
    base_url: str = "https://api.deepseek.com"
    timeout: int = 90
    temperature: float = 0.0
    max_tokens: int = 4096
    disable_thinking: bool = True
    json_mode: bool = True


class DeepSeekClient:
    def __init__(self, config: DeepSeekConfig | None = None, api_key: str | None = None) -> None:
        self.config = config or DeepSeekConfig()
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is required for online DeepSeek runs.")
        self.client = OpenAI(api_key=self.api_key, base_url=self.config.base_url, timeout=self.config.timeout)

    def chat_text(self, messages: list[dict], retries: int = 3, json_mode: bool = False) -> str:
        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                kwargs: dict[str, Any] = {
                    "model": self.config.model,
                    "messages": messages,
                    "stream": False,
                    "temperature": self.config.temperature,
                    "max_tokens": self.config.max_tokens,
                }
                if self.config.disable_thinking:
                    kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
                if json_mode and self.config.json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                response = self._create_completion(kwargs)
                return response.choices[0].message.content or ""
            except Exception as exc:
                last_error = exc
                time.sleep(min(2**attempt, 10))
        raise RuntimeError(f"DeepSeek request failed after {retries} attempts: {last_error}")

    def _create_completion(self, kwargs: dict[str, Any]) -> Any:
        try:
            return self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            message = str(exc).lower()
            if "response_format" not in kwargs or "response_format" not in message:
                raise
            fallback_kwargs = dict(kwargs)
            fallback_kwargs.pop("response_format", None)
            return self.client.chat.completions.create(**fallback_kwargs)

    def chat_json(self, messages: list[dict], retries: int = 3) -> dict:
        content = ""
        last_error: Exception | None = None
        current_messages = messages
        for attempt in range(1, retries + 1):
            try:
                content = self.chat_text(current_messages, retries=1, json_mode=True)
                return parse_json_object(content)
            except Exception as exc:
                last_error = exc
                if attempt < retries:
                    current_messages = messages + [
                        {
                            "role": "user",
                            "content": (
                                "Your previous answer was invalid JSON. Regenerate the answer as one complete "
                                "JSON object only. Use UTF-8 Chinese characters directly, not escaped unicode. "
                                "Do not include Markdown fences, comments, or trailing text."
                            ),
                        }
                    ]
                    time.sleep(min(2**attempt, 10))
        preview = content[:1000].replace("\n", "\\n")
        tail = content[-1000:].replace("\n", "\\n")
        raise ValueError(
            f"Could not parse JSON response after {retries} attempts: {last_error}; "
            f"content_preview={preview}; content_tail={tail}"
        ) from last_error


def parse_json_object(content: str) -> dict:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        span = find_first_complete_json_object(text)
        if span:
            start, end = span
            return json.loads(text[start:end])
        raise


def find_first_complete_json_object(text: str) -> tuple[int, int] | None:
    start = text.find("{")
    if start < 0:
        return None

    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        char = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return start, idx + 1
    return None
