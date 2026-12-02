"""Provider adapters against mocked HTTP. Response shapes follow each vendor's documented format."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from ledger.config import ModelSpec
from ledger.providers import CallParams, ProviderError, provider_class

P = CallParams(temperature=0.7, max_tokens=1234, system_prompt=None)


def spec(provider, name="m-1", **params):
    return ModelSpec(id="t", provider=provider, model_name=name, display_name="T", owner="O", params=params)


async def call(provider, model, response, status=200, params=P, headers=None):
    cls = provider_class(provider)
    async with httpx.AsyncClient() as client:
        prov = cls("test-key", client)
        url, *_ = prov.build_request(model, "Hello?", params)
        with respx.mock(assert_all_called=True) as mock:
            route = mock.post(url).mock(
                return_value=httpx.Response(status, json=response, headers=headers or {})
            )
            result, sent = await prov.complete(model, "Hello?", params)
            req = route.calls.last.request
            return result, sent, json.loads(req.content), req.headers


OPENAI_OK = {
    "id": "chatcmpl-1",
    "model": "gpt-6-astra-20260903",
    "system_fingerprint": "fp_abc",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "Answer."}, "finish_reason": "stop"}
    ],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 50,
        "total_tokens": 60,
        "completion_tokens_details": {"reasoning_tokens": 30},
    },
}


async def test_openai_request_and_parse():
    res, sent, body, headers = await call(
        "openai", spec("openai", "gpt-6-astra", supports_temperature=False), OPENAI_OK
    )
    assert body["model"] == "gpt-6-astra" and body["messages"] == [{"role": "user", "content": "Hello?"}]
    assert "temperature" not in body and body["max_completion_tokens"] == 1234 and "max_tokens" not in body
    assert headers["authorization"] == "Bearer test-key"
    assert (
        res.text == "Answer." and res.returned_model == "gpt-6-astra-20260903" and res.fingerprint == "fp_abc"
    )
    assert res.usage == {"input_tokens": 10, "output_tokens": 50, "reasoning_tokens": 30, "total_tokens": 60}
    assert sent.temperature is None and not sent.temperature_supported


async def test_openai_compatible_with_temperature_and_system_prompt():
    params = CallParams(temperature=0.7, max_tokens=100, system_prompt="Be brief.")
    res, sent, body, _ = await call(
        "xai", spec("xai", "grok-4.7"), {**OPENAI_OK, "model": "grok-4.7-1101"}, params=params
    )
    assert body["temperature"] == 0.7 and body["max_completion_tokens"] == 100
    assert body["messages"][0] == {"role": "system", "content": "Be brief."}
    assert res.returned_model == "grok-4.7-1101" and sent.system_prompt == "Be brief."


async def test_mistral_keeps_only_text_chunks():
    resp = {
        **OPENAI_OK,
        "model": "mistral-large-4-0",
        "choices": [
            {
                "message": {
                    "content": [
                        {"type": "thinking", "thinking": [{"type": "text", "text": "secret reasoning"}]},
                        {"type": "text", "text": "Final answer."},
                    ]
                },
                "finish_reason": "stop",
            }
        ],
    }
    res, _, body, _ = await call("mistral", spec("mistral", "mistral-large-4-0"), resp)
    assert res.text == "Final answer." and body["max_tokens"] == 1234


async def test_openrouter_records_serving_host_and_routing():
    resp = {**OPENAI_OK, "model": "meta/muse-wonder", "provider": "Google Vertex"}
    m = spec("openrouter", "meta/muse-wonder", extra={"provider": {"data_collection": "deny"}})
    res, sent, body, headers = await call("openrouter", m, resp)
    assert res.serving_provider == "Google Vertex" and body["provider"] == {"data_collection": "deny"}
    assert sent.extra == {"provider": {"data_collection": "deny"}} and headers["x-title"] == "Model Ledger"


async def test_deepseek_fingerprint():
    res, *_ = await call(
        "deepseek",
        spec("deepseek", "deepseek-v4-pro"),
        {**OPENAI_OK, "model": "deepseek-v4-pro", "system_fingerprint": "fp_v4_0813"},
    )
    assert res.fingerprint == "fp_v4_0813"


async def test_anthropic_excludes_thinking_and_reports_version():
    resp = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-fable-5-2",
        "content": [
            {"type": "thinking", "thinking": "hidden"},
            {"type": "text", "text": "Part one. "},
            {"type": "text", "text": "Part two."},
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 12, "output_tokens": 40},
    }
    res, sent, body, headers = await call(
        "anthropic", spec("anthropic", "claude-fable-5-2", supports_temperature=False, max_tokens=16000), resp
    )
    assert (
        res.text == "Part one. Part two."
        and res.returned_model == "claude-fable-5-2"
        and res.finish_reason == "end_turn"
    )
    assert "temperature" not in body and body["max_tokens"] == 16000 and sent.max_tokens == 16000
    assert headers["x-api-key"] == "test-key" and headers["anthropic-version"]
    assert res.usage["total_tokens"] == 52


async def test_anthropic_refusal_stop_reason_is_kept():
    resp = {
        "model": "claude-x",
        "content": [],
        "stop_reason": "refusal",
        "usage": {"input_tokens": 1, "output_tokens": 0},
    }
    res, *_ = await call("anthropic", spec("anthropic"), resp)
    assert res.status == "empty" and res.finish_reason == "refusal"


async def test_google_parse_and_thinking_tokens():
    resp = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "thought summary", "thought": True}, {"text": "Visible answer."}]
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 8,
            "candidatesTokenCount": 20,
            "thoughtsTokenCount": 100,
            "totalTokenCount": 128,
        },
        "modelVersion": "gemini-4-carbon-001",
        "responseId": "r1",
    }
    res, _, body, headers = await call(
        "google", spec("google", "gemini-4-carbon", supports_temperature=False), resp
    )
    assert res.text == "Visible answer." and res.returned_model == "gemini-4-carbon-001"
    assert res.usage["output_tokens"] == 120 and res.usage["reasoning_tokens"] == 100
    assert body["generationConfig"] == {"maxOutputTokens": 1234} and headers["x-goog-api-key"] == "test-key"


async def test_google_blocked_prompt_is_a_result():
    resp = {
        "promptFeedback": {"blockReason": "SAFETY"},
        "usageMetadata": {"promptTokenCount": 8},
        "modelVersion": "gemini-4-carbon-001",
    }
    res, *_ = await call("google", spec("google"), resp)
    assert res.status == "blocked" and res.text is None and res.finish_reason == "prompt_blocked:SAFETY"


@pytest.mark.parametrize(
    "status,retryable", [(429, True), (503, True), (529, True), (400, False), (401, False)]
)
async def test_http_errors_classified(status, retryable):
    with pytest.raises(ProviderError) as e:
        await call(
            "openai",
            spec("openai"),
            {"error": {"message": "nope"}},
            status=status,
            headers={"retry-after": "7"},
        )
    assert e.value.status_code == status and e.value.retryable is retryable
    assert e.value.body == {"error": {"message": "nope"}}
    assert e.value.retry_after == 7.0


async def test_timeout_is_retryable():
    cls = provider_class("openai")
    async with httpx.AsyncClient() as client:
        prov = cls("k", client)
        with respx.mock() as mock:
            mock.post("https://api.openai.com/v1/chat/completions").mock(
                side_effect=httpx.ReadTimeout("slow")
            )
            with pytest.raises(ProviderError) as e:
                await prov.complete(spec("openai"), "Hi", P)
    assert e.value.kind == "timeout" and e.value.retryable


# --- local (Ollama) ------------------------------------------------------------------------------
DIGEST = "a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72"
OLLAMA_TAGS = {"models": [{"name": "llama3.2:3b", "model": "llama3.2:3b", "digest": DIGEST}]}
OLLAMA_CHAT = {
    "id": "chatcmpl-9",
    "model": "llama3.2:3b",
    "system_fingerprint": "fp_ollama",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "Meta made me."}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
}


async def test_local_records_weights_digest_and_runtime_and_sends_no_key():
    model = spec("local", "llama3.2:3b", max_tokens=2048)
    async with httpx.AsyncClient() as client:
        prov = provider_class("local")(None, client)
        with respx.mock(assert_all_called=True) as mock:
            tags = mock.get("http://localhost:11434/api/tags").mock(
                return_value=httpx.Response(200, json=OLLAMA_TAGS)
            )
            mock.get("http://localhost:11434/api/version").mock(
                return_value=httpx.Response(200, json={"version": "0.34.2"})
            )
            chat = mock.post("http://localhost:11434/v1/chat/completions").mock(
                return_value=httpx.Response(200, json=OLLAMA_CHAT)
            )
            res, sent = await prov.complete(model, "Hello?", P)
            await prov.complete(model, "Hello again?", P)
    assert res.text == "Meta made me." and res.status == "ok"
    assert res.returned_model == f"llama3.2:3b@sha256:{DIGEST}" and res.fingerprint == "ollama 0.34.2"
    body = json.loads(chat.calls.last.request.content)
    assert body["temperature"] == 0.7 and body["max_tokens"] == 2048 and body["model"] == "llama3.2:3b"
    assert "authorization" not in chat.calls.last.request.headers
    assert tags.call_count == 1  # identity looked up once per run, not per call
    assert provider_class("local").env_var == "" and sent.max_tokens == 2048


async def test_local_model_not_installed_is_an_error_not_a_call():
    async with httpx.AsyncClient() as client:
        prov = provider_class("local")(None, client)
        with respx.mock(assert_all_called=False) as mock:
            mock.get("http://localhost:11434/api/tags").mock(
                return_value=httpx.Response(200, json={"models": []})
            )
            chat = mock.post("http://localhost:11434/v1/chat/completions")
            with pytest.raises(ProviderError, match="ollama pull llama3.2:3b") as e:
                await prov.complete(spec("local", "llama3.2:3b"), "Hello?", P)
    assert not e.value.retryable and not chat.called


async def test_local_ollama_not_running_is_a_retryable_network_error():
    async with httpx.AsyncClient() as client:
        prov = provider_class("local")(None, client, "http://127.0.0.1:9/v1")
        with respx.mock(assert_all_called=False) as mock:
            mock.get("http://127.0.0.1:9/api/tags").mock(side_effect=httpx.ConnectError("refused"))
            with pytest.raises(ProviderError, match="ollama serve") as e:
                await prov.complete(spec("local", "llama3.2:3b"), "Hello?", P)
    assert e.value.retryable and e.value.kind == "network"
