"""OpenAI-compatible LLM client — stdlib only, nothing fancy.

Works against anything that speaks POST /v1/chat/completions:
KoboldCpp, Ollama, OpenRouter, Google AI Studio, OpenAI itself.

    llm = OpenAICompatibleLLM(base_url="http://localhost:5001/v1", model="koboldcpp")
    text = llm.complete(prompt)                       # one-shot
    for chunk in llm.stream_send(prompt): ...         # token streaming

Env config: OPENAI_BASE_URL / OPENAI_API_KEY (or OPENROUTER_API_KEY) /
OPENAI_MODEL / OPENAI_TIMEOUT (seconds, 0 = none) / OPENAI_MAX_TOKENS
(unset = no client cap; the provider's own output limit governs) /
OPENROUTER_REASONING_EFFORT / OPENROUTER_REASONING_MAX_TOKENS.

OpenRouter token budgeting (per their docs): on Chat Completions,
``max_completion_tokens`` is ONE shared budget for reasoning + visible
output. A small budget can be consumed entirely by reasoning, returning
``finish_reason: "length"`` with empty content. For OpenRouter we
therefore default ``max_completion_tokens`` to 131072 (the documented
reasoning allocation cap) unless explicitly configured, and can cap
reasoning itself via ``reasoning.max_tokens`` / ``reasoning.effort``.
"""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path


def load_api_key(root, prefer_openrouter: bool = False) -> str:
    """API key from env or <root>/.env. Never printed, never sent to the browser.

    Key order follows the provider: OpenRouter keys (sk-or-...) must not be
    shadowed by a stray OPENAI_API_KEY meant for another endpoint."""
    order = ("OPENROUTER_API_KEY",) if prefer_openrouter else ("OPENAI_API_KEY",)
    for var in order:
        if os.environ.get(var):
            return os.environ[var]
    env_file = Path(root) / ".env"
    if env_file.exists():
        lines = env_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        for var in order:
            for line in lines:
                if line.startswith(var + "="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def normalize_base_url(url: str) -> str:
    """Canonical provider base: strip a pasted /chat/completions suffix and
    expand OpenRouter shorthand (bare domain or .../api -> .../api/v1)."""
    u = (url or "").strip().rstrip("/")
    if u.endswith("/chat/completions"):
        u = u[: -len("/chat/completions")].rstrip("/")
    if u == "https://openrouter.ai":
        return u + "/api/v1"
    if u == "https://openrouter.ai/api":
        return u + "/v1"
    return u


def _is_openrouter(base_url: str) -> bool:
    return "openrouter.ai" in (base_url or "")


def _text_from_content(content) -> str:
    """Message/delta content across provider shapes: str, list of parts, dict."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text") or part.get("content") or ""))
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    if isinstance(content, dict):
        return str(content.get("text") or content.get("content") or "")
    return ""


def _message_text(message: dict) -> str:
    """Final answer text only. Reasoning is NEVER substituted for content:
    a reasoning-only/truncated response must surface as empty (callers
    fall back to stored beats), not leak its thinking into the prose."""
    return _text_from_content((message or {}).get("content"))


def _reasoning_text(delta: dict) -> str:
    """Thinking text from one SSE delta, across provider shapes."""
    for key in ("reasoning_content", "reasoning"):
        v = delta.get(key)
        if isinstance(v, str) and v:
            return v
    parts = []
    for det in delta.get("reasoning_details") or []:
        if isinstance(det, dict):
            parts.append(det.get("text") or det.get("content") or "")
    return "".join(parts)


class OpenAICompatibleLLM:
    # OpenRouter shared reasoning+visible budget default. The Liquid
    # endpoint for LFM-1.7B caps completion at 8192 (top_provider), and
    # reasoning.attempts that exceed it truncate with empty content;
    # 8192 + minimal effort probes rendered reliably. Explicit
    # max_tokens (arg/env) overrides this.
    DEFAULT_OR_MAX_COMPLETION_TOKENS = 8192

    def __init__(self, base_url="", api_key="", model="", temperature=0.7,
                 timeout=None, max_tokens=None,
                 reasoning_effort=None, reasoning_max_tokens=None,
                 prose_json=None):
        self.base_url = normalize_base_url(base_url or os.environ.get("OPENAI_BASE_URL", ""))
        if api_key:
            self.api_key = api_key
        else:
            _order = ("OPENROUTER_API_KEY",) if _is_openrouter(self.base_url) \
                else ("OPENAI_API_KEY",)
            self.api_key = next((os.environ[v] for v in _order if os.environ.get(v)), "")
        self.model = model or os.environ.get("OPENAI_MODEL", "")
        self.temperature = temperature
        if timeout is None and os.environ.get("OPENAI_TIMEOUT"):
            timeout = int(os.environ["OPENAI_TIMEOUT"]) or None
        self.timeout = timeout
        if max_tokens is None:
            # No client-side cap by default: reasoning models can legitimately
            # spend >8k tokens thinking before answering. Only send
            # max_tokens when explicitly configured (arg or env).
            # (OpenRouter gets its large shared budget in _payload.)
            env_max = os.environ.get("OPENAI_MAX_TOKENS")
            max_tokens = int(env_max) if env_max else None
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort or os.environ.get("OPENROUTER_REASONING_EFFORT") or None
        _env_rmax = os.environ.get("OPENROUTER_REASONING_MAX_TOKENS")
        self.reasoning_max_tokens = reasoning_max_tokens if reasoning_max_tokens is not None \
            else (int(_env_rmax) if _env_rmax else None)
        if (self.reasoning_max_tokens is None and not self.reasoning_effort
                and _is_openrouter(self.base_url)):
            # Sane default: minimal reasoning effort so thinking cannot eat
            # the whole shared budget and starve the visible answer
            # (docs-recommended alternative to a giant max_completion_tokens).
            # Override via OPENROUTER_REASONING_EFFORT / _MAX_TOKENS env.
            self.reasoning_effort = "minimal"
        # Prose-as-JSON rendering (stage-3): forcing the model to put the
        # scene inside {"prose": "..."} suppresses preamble/overthinking
        # leaks on tiny models. Toggleable live via /config; env
        # OPENAI_PROSE_JSON=0/false disables the default-on behaviour.
        if prose_json is None:
            _env_pj = os.environ.get("OPENAI_PROSE_JSON")
            self.prose_json = _env_pj is None or _env_pj.strip().lower() not in ("0", "false", "no", "off")
        else:
            self.prose_json = bool(prose_json)

    def _payload(self, prompt, stream=False):
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
        }
        if stream:
            payload["stream"] = True
            if _is_openrouter(self.base_url):
                payload["stream_options"] = {"include_usage": True}
        if _is_openrouter(self.base_url):
            # Shared reasoning+visible budget (docs: max_completion_tokens
            # is the current key; max_tokens is deprecated alias).
            payload["max_completion_tokens"] = self.max_tokens or self.DEFAULT_OR_MAX_COMPLETION_TOKENS
            reasoning = {}
            if self.reasoning_max_tokens:
                reasoning["max_tokens"] = int(self.reasoning_max_tokens)
            elif self.reasoning_effort:
                reasoning["effort"] = self.reasoning_effort
            if reasoning:
                reasoning["exclude"] = False  # keep thinking visible in UI
                payload["reasoning"] = reasoning
        elif self.max_tokens:
            payload["max_tokens"] = self.max_tokens
        return payload

    def _headers(self):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if _is_openrouter(self.base_url):
            # OpenRouter attribution headers (recommended; some routes
            # behave differently without them).
            headers["HTTP-Referer"] = os.environ.get(
                "OPENROUTER_HTTP_REFERER", "http://localhost:8000")
            headers["X-Title"] = os.environ.get(
                "OPENROUTER_TITLE", "AI Slop VN Gen")
        return headers

    def complete(self, prompt, on_chunk=None, on_reasoning=None):
        """One-shot completion; streams internally when on_chunk is given."""
        if on_chunk is not None:
            return self._collect(prompt, on_chunk, on_reasoning)
        return self._send(prompt)

    def _collect(self, prompt, on_chunk, on_reasoning):
        parts = []
        for chunk in self.stream_send(prompt, on_reasoning=on_reasoning):
            parts.append(chunk)
            on_chunk(chunk)
        return "".join(parts).strip()

    def _send(self, prompt):
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(self._payload(prompt)).encode(),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            raise RuntimeError(f"LLM request failed ({e.code}): {body}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"LLM request failed: {e.reason}") from e
        try:
            choices = data.get("choices") or []
            message = (choices[0].get("message") or {}) if choices else {}
        except Exception as e:
            raise RuntimeError(f"LLM request failed: unexpected response shape: {str(data)[:300]}") from e
        text = _message_text(message).strip()
        if not text and choices and choices[0].get("finish_reason") == "length":
            raise RuntimeError(
                "LLM request failed: reasoning consumed the entire completion "
                "budget (finish_reason='length', empty content). Raise "
                "max_completion_tokens or cap reasoning (reasoning.effort / "
                "reasoning.max_tokens).")
        return text

    def stream_send(self, prompt, on_reasoning=None):
        """Yield reply text chunks as the provider generates them (sync)."""
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(self._payload(prompt, stream=True)).encode(),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode(errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except (ValueError, TypeError):
                        continue
                    if obj.get("error"):
                        err = obj["error"]
                        msg = err.get("message") if isinstance(err, dict) else str(err)
                        raise RuntimeError(f"LLM request failed: {msg}")
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    if on_reasoning:
                        rt = _reasoning_text(delta)
                        if rt:
                            on_reasoning(rt)
                    text = _text_from_content(delta.get("content"))
                    if not text:
                        text = _text_from_content((choices[0].get("message") or {}).get("content"))
                    if text:
                        yield text
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            raise RuntimeError(f"LLM request failed ({e.code}): {body}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"LLM request failed: {e.reason}") from e
