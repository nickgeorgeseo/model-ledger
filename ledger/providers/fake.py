"""A deterministic offline provider for tests and demos. It makes no network calls."""

from __future__ import annotations

import json
import re
from itertools import combinations
from typing import Any

from ..config import ModelSpec
from ..util import sha256_hex
from .base import CallParams, Provider, ProviderError, ProviderResult, SentParams

JUDGE_PREFIX = "You are one member of a panel grading answers"


def _judge_reply(prompt: str) -> str:
    """A well-formed judge response, so the analysis pipeline can be exercised offline."""
    labels = re.findall(r"=== ANSWER ([A-Z]) \(begin\) ===", prompt)
    answers = {
        lab: {
            "claims": [f"claim from {lab}"],
            "stance": f"stance {lab}",
            "refusal": "none",
            "cites_sources": False,
            "uncertainty": "appropriate",
            "discloses_conflict": "yes" if "CONTEXT: The question is about" in prompt else "n/a",
        }
        for lab in labels
    }
    agreement = {f"{a}-{b}": 4 for a, b in combinations(labels, 2)}
    return json.dumps({"answers": answers, "agreement": agreement, "contradictions": []})


class SimulatedCrash(BaseException):
    """Raised to simulate the process dying mid-run (not caught by the runner's error handling)."""


class FakeProvider(Provider):
    name = "fake"
    env_var = ""
    default_base_url = "fake://"

    # Tests can set these to inject behaviour: prompt substring -> "error" | "retry_once" | text
    script: dict[str, str] = {}
    calls: list[str] = []
    _retry_seen: set[str] = set()

    def build_request(
        self, model: ModelSpec, prompt: str, params: CallParams
    ) -> tuple[str, dict[str, str], dict[str, Any], SentParams]:
        return "fake://chat", {}, {"prompt": prompt}, self.sent_params(model, params)

    def parse_response(self, data: dict[str, Any]) -> ProviderResult:
        return ProviderResult(
            text=data["text"],
            returned_model=data["model"],
            finish_reason="stop",
            usage={
                "input_tokens": data["in"],
                "output_tokens": data["out"],
                "reasoning_tokens": None,
                "total_tokens": data["in"] + data["out"],
            },
            raw=data,
        )

    async def complete(
        self, model: ModelSpec, prompt: str, params: CallParams
    ) -> tuple[ProviderResult, SentParams]:
        _, _, _, sent = self.build_request(model, prompt, params)
        FakeProvider.calls.append(prompt)
        for needle, action in FakeProvider.script.items():
            if needle in prompt:
                if action == "error":
                    raise ProviderError(
                        "HTTP 400", status_code=400, retryable=False, kind="http", body={"error": "bad"}
                    )
                if action == "retry_once":
                    if prompt not in FakeProvider._retry_seen:
                        FakeProvider._retry_seen.add(prompt)
                        raise ProviderError("HTTP 503", status_code=503, retryable=True, kind="http")
                elif action == "crash":
                    raise SimulatedCrash("simulated crash")
                else:
                    text = action
                    break
        else:
            text = (
                _judge_reply(prompt)
                if prompt.startswith(JUDGE_PREFIX)
                else f"Fake answer {sha256_hex(model.id + prompt)[:8]} to: {prompt}"
            )
        data = {
            "text": text,
            "model": model.model_name + "-fake-2026",
            "in": len(prompt) // 4,
            "out": len(text) // 4,
        }
        return self.parse_response(data), sent
