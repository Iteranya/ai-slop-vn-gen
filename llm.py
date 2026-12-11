"""OpenAI-compatible LLM client — stdlib only, nothing fancy.

Works against anything that speaks POST /v1/chat/completions:
KoboldCpp, Ollama, OpenRouter, Google AI Studio, OpenAI itself.

    llm = OpenAICompatibleLLM(base_url="http://localhost:5001/v1", model="koboldcpp")
    text = llm.complete(prompt)                       # one-shot
    for chunk in llm.stream_send(prompt): ...         # token streaming

Env config: OPENAI_BASE_URL / OPENAI_API_KEY (or OPENROUTER_API_KEY) /
OPENAI_MODEL / OPENAI_TIMEOUT (seconds, 0 = none) / OPENAI_MAX_TOKENS (8192).
"""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path


def load_api_key(root) -> str:
    """API key from env or <root>/.env. Never printed, never sent to the browser."""
    for var in ("OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        if os.environ.get(var):
            return os.environ[var]
    env_file = Path(root) / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            for var in ("OPENAI_API_KEY", "OPENROUTER_API_KEY"):
                if line.startswith(var + "="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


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
    def __init__(self, base_url="", api_key="", model="", temperature=0.7,
                 timeout=None, max_tokens=None):
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model = model or os.environ.get("OPENAI_MODEL", "")
        self.temperature = temperature
        if timeout is None and os.environ.get("OPENAI_TIMEOUT"):
            timeout = int(os.environ["OPENAI_TIMEOUT"]) or None
        self.timeout = timeout
        if max_tokens is None:
            max_tokens = int(os.environ["OPENAI_MAX_TOKENS"]) if os.environ.get("OPENAI_MAX_TOKENS") else 8192
        self.max_tokens = max_tokens

    def _payload(self, prompt, stream=False):
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
        }
        if stream:
            payload["stream"] = True
        if self.max_tokens:
            payload["max_tokens"] = self.max_tokens
        return payload

    def _headers(self):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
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
        return data["choices"][0]["message"]["content"].strip()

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
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    if on_reasoning:
                        rt = _reasoning_text(delta)
                        if rt:
                            on_reasoning(rt)
                    content = delta.get("content")
                    if content is None:
                        content = (choices[0].get("message") or {}).get("content")
                    if content:
                        yield content
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            raise RuntimeError(f"LLM request failed ({e.code}): {body}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"LLM request failed: {e.reason}") from e
