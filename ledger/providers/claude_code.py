"""Claude models through your own Claude subscription (Pro or Max), by running the official `claude` CLI.

Used only by `ledger watch`; `ledger run` refuses it. Each call is one fresh, single-turn, headless process,
with the prompt on stdin and an empty temporary directory as its working directory:

    claude -p --output-format json --model <model_name> --max-turns 1 --tools "" --system-prompt ""
           --setting-sources "" --strict-mcp-config --safe-mode --no-session-persistence [--effort <level>]

This measures the product you use, not the raw model. Even with an empty system prompt and no tools, Claude
Code adds context of its own (about 870 tokens in Claude Code 2.1.337) that cannot be seen or turned off, and
a CLI update can change answers by itself. So every record carries

    returned_model_version     the model the CLI reports it used
    returned_fingerprint       "claude-code <CLI version>"
    token_usage.input_tokens   everything the model read, the hidden context included

and the watch report shows a change in any of them. Your own CLAUDE.md, plugins, hooks, MCP servers and
settings are all switched off (`--safe-mode`, `--setting-sources ""`, `--strict-mcp-config`), so answers do
not depend on how your Claude Code is set up.

Money: the CLI runs with every ANTHROPIC_* and CLAUDE_CODE_USE_* variable removed from its environment, so an
API key, another endpoint, or a cloud backend can never be used; user settings are not loaded, so neither is an
apiKeyHelper; and nothing runs unless `claude auth status` says the CLI is signed in with a claude.ai
subscription. Calls count against your plan's usage limits instead. When the CLI reports a limit, the error is
of kind "quota", and the run stops cleanly so it can be resumed later.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import tempfile
import weakref
from typing import Any

import httpx

from ..config import ModelSpec
from .base import RETRYABLE_STATUS, CallParams, Provider, ProviderError, ProviderResult, SentParams

# Path of the `claude` executable; default: the one on PATH. Tests point it at a stand-in script.
BIN_ENV = "LEDGER_CLAUDE_BIN"
SUBSCRIPTION_AUTH = "claude.ai"
DEFAULT_TIMEOUT_S = 300.0
# Removed from the CLI's environment: anything that could make it bill an API account or use another backend.
STRIPPED_PREFIXES = ("ANTHROPIC_", "CLAUDE_CODE_USE_", "AWS_BEARER_TOKEN_BEDROCK")

USAGE_LIMIT_RE = re.compile(
    r"\b(usage|session|weekly|5-hour|five-hour|rate)[ -]limit|\bhit your( \w+)? limit|\blimit reached|"
    r"\bout of (extra )?usage",
    re.IGNORECASE,
)
AUTH_RE = re.compile(
    r"not logged in|please run /login|/login to|invalid api key|authentication|unauthori[sz]ed|"
    r"oauth token|credentials? (have |has )?expired",
    re.IGNORECASE,
)
TRANSIENT_RE = re.compile(
    r"overloaded|internal server error|service unavailable|bad gateway|gateway timeout|"
    r"connection (error|reset|refused)|econnreset|etimedout|socket hang up|network error",
    re.IGNORECASE,
)
# The parts of the CLI's JSON result kept on each record. Session ids, request ids and the credential's expiry
# are left out: they identify a session or an account, not the answer.
RAW_FIELDS = (
    "type",
    "subtype",
    "is_error",
    "stop_reason",
    "terminal_reason",
    "num_turns",
    "duration_ms",
    "duration_api_ms",
    "api_error_status",
    "safety_stops",
    "permission_denials",
    "usage",
    "modelUsage",
    "total_cost_usd",  # the CLI's list-price estimate; a subscription is not billed per call
)


def claude_binary() -> str | None:
    return os.environ.get(BIN_ENV) or shutil.which("claude")


def cli_env() -> dict[str, str]:
    """This process's environment without the variables that could make the CLI bill an API account."""
    return {k: v for k, v in os.environ.items() if not k.startswith(STRIPPED_PREFIXES)}


def cli_flags(model: ModelSpec) -> list[str]:
    flags = [
        "-p",
        "--output-format",
        "json",
        "--model",
        model.model_name,
        "--max-turns",
        "1",
        "--tools",
        "",
        "--system-prompt",
        "",
        "--setting-sources",
        "",
        "--strict-mcp-config",
        "--safe-mode",
        "--no-session-persistence",
    ]
    effort = model.params.get("effort")
    if effort:
        flags += ["--effort", str(effort)]
    return flags


def classify_failure(message: str, status: int | None = None, body: Any = None) -> ProviderError:
    """A failed call as a ProviderError: a usage limit stops the run (kind quota), a sign-in problem too (auth),
    an overloaded or unreachable service is retried, anything else is recorded once."""
    text = (message or "").strip()[:2000] or "claude reported an error with no message"
    if status == 429 or USAGE_LIMIT_RE.search(text):
        return ProviderError(f"usage limit: {text}", status_code=status, kind="quota", body=body)
    if status in (401, 403) or AUTH_RE.search(text):
        return ProviderError(f"sign-in: {text}", status_code=status, kind="auth", body=body)
    transient = (status is not None and status in RETRYABLE_STATUS) or bool(TRANSIENT_RE.search(text))
    return ProviderError(text, status_code=status, retryable=transient, kind="cli", body=body)


def _json_result(stdout: str) -> dict[str, Any] | None:
    """The CLI's JSON result: the whole output, or else its last line that parses as an object."""
    text = stdout.strip()
    for candidate in [text, *reversed(text.splitlines())]:
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return None


class ClaudeCodeProvider(Provider):
    name = "claude_code"
    env_var = ""  # no API key, ever
    default_base_url = ""

    def __init__(self, api_key: str | None, client: httpx.AsyncClient | None, base_url: str | None = None):
        super().__init__(None, client, base_url)  # type: ignore[arg-type]
        self._identity: dict[str, Any] | None = None
        self._lock = asyncio.Lock()
        # An empty working directory, so no project file or CLAUDE.md is ever in view.
        self.workdir = tempfile.mkdtemp(prefix="ledger-watch-")
        weakref.finalize(self, shutil.rmtree, self.workdir, True)

    # --- subprocesses -------------------------------------------------------------------------
    async def _exec(self, args: list[str], stdin: bytes | None, timeout: float) -> tuple[int, str, str]:
        binary = claude_binary()
        if not binary:
            raise ProviderError(
                "the `claude` CLI was not found on PATH (install Claude Code, or set LEDGER_CLAUDE_BIN)",
                kind="auth",
            )
        try:
            proc = await asyncio.create_subprocess_exec(
                binary,
                *args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=cli_env(),
                cwd=self.workdir,
            )
        except OSError as e:
            raise ProviderError(f"could not start {binary}: {e}", kind="auth") from None
        try:
            out, err = await asyncio.wait_for(proc.communicate(stdin), timeout=timeout)
        except BaseException as e:  # a timeout, or the run being interrupted: never leave the process behind
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            if isinstance(e, TimeoutError):
                raise ProviderError(
                    f"timeout: claude gave no answer in {timeout:.0f}s", retryable=True, kind="timeout"
                ) from None
            raise
        return proc.returncode or 0, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")

    async def identity(self) -> dict[str, Any]:
        """The CLI version and sign-in method, checked once per run. Refuses anything but a claude.ai
        subscription, so a run can never be billed to an API account."""
        async with self._lock:
            if self._identity is None:
                code, out, err = await self._exec(["--version"], None, 60)
                version = (out.strip().split() or ["unknown"])[0]
                if code != 0:
                    raise classify_failure(f"`claude --version` failed: {err or out}")
                code, out, err = await self._exec(["auth", "status"], None, 60)
                status = _json_result(out) or {}
                method = status.get("authMethod")
                if code != 0 or not status.get("loggedIn") or method != SUBSCRIPTION_AUTH:
                    raise ProviderError(
                        f"the claude CLI must be signed in with a claude.ai subscription (it reports "
                        f"authMethod={method!r}, loggedIn={status.get('loggedIn')!r}); run `claude auth login`. "
                        "API keys are never used by `ledger watch`.",
                        kind="auth",
                    )
                self._identity = {"cli_version": version, "auth_method": method}
            return self._identity

    # --- Provider interface -------------------------------------------------------------------
    def sent_params(self, model: ModelSpec, params: CallParams) -> SentParams:
        return SentParams(
            temperature=None,
            max_tokens=0,  # the CLI sets its own output cap; it cannot be chosen
            system_prompt="",
            temperature_supported=False,
            extra={
                "surface": "claude-code-cli",
                "argv": cli_flags(model),
                "effort": model.params.get("effort"),
                "hidden_context": "Claude Code adds its own context; token_usage.input_tokens includes it",
            },
        )

    def parse_response(self, data: dict[str, Any]) -> ProviderResult:
        raw = {k: data[k] for k in RAW_FIELDS if k in data}
        if data.get("is_error") or data.get("subtype", "success") != "success":
            status = data.get("api_error_status")
            raise classify_failure(
                str(data.get("result") or data.get("subtype") or ""),
                int(status) if isinstance(status, int) else None,
                raw,
            )
        per_model: dict[str, Any] = data.get("modelUsage") or {}
        elsewhere = sorted(
            k for k, v in per_model.items() if (v or {}).get("provider", "firstParty") != "firstParty"
        )
        if elsewhere:
            raise ProviderError(
                f"the CLI answered through another backend ({elsewhere}), not your Claude subscription",
                kind="auth",
                body=raw,
            )
        returned = (
            max(per_model, key=lambda k: int((per_model[k] or {}).get("outputTokens") or 0))
            if per_model
            else None
        )
        u = data.get("usage") or {}
        inp = sum(
            int(u.get(k) or 0)
            for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )
        out = int(u.get("output_tokens") or 0)
        text = data.get("result")
        stop = data.get("stop_reason")
        if stop == "refusal":
            status = "blocked"
        elif isinstance(text, str) and text.strip():
            status = "ok"
        else:
            status = "empty"
        return ProviderResult(
            text=text if isinstance(text, str) else None,
            returned_model=returned,
            finish_reason=stop,
            usage={
                "input_tokens": inp,
                "output_tokens": out,
                "reasoning_tokens": (u.get("output_tokens_details") or {}).get("thinking_tokens"),
                "total_tokens": inp + out,
            },
            raw=raw,
            status=status,
            serving_provider="claude.ai subscription",
        )

    async def complete(
        self, model: ModelSpec, prompt: str, params: CallParams
    ) -> tuple[ProviderResult, SentParams]:
        ident = await self.identity()
        sent = self.sent_params(model, params)
        timeout = float(model.params.get("timeout_s") or DEFAULT_TIMEOUT_S)
        code, out, err = await self._exec(cli_flags(model), prompt.encode("utf-8"), timeout)
        data = _json_result(out)
        if data is None:
            raise classify_failure(f"claude exited {code}: {(err or out).strip()[:1500]}")
        result = self.parse_response(data)
        result.fingerprint = f"claude-code {ident['cli_version']}"
        return result, sent
