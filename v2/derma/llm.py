"""A small client for an OpenAI-compatible chat API (DeepSeek by default)."""
import json
import re
import time

import httpx


class LLMError(Exception):
    """A failed chat call. Its text holds the kind and status only: never the key or the prompt."""

    def __init__(self, kind: str, status: int | None = None):
        self.kind = kind            # timeout | network | http | empty | bad_response
        self.status = status
        super().__init__(kind if status is None else f"{kind} {status}")


def _whole_sentences(text: str) -> str:
    ends = [m.end() for m in re.finditer(r"[.!?؟…\n]", text)]
    return text[:ends[-1]].rstrip() if ends else text


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, *, extra_body: dict | None = None,
                 timeout: float = 30.0, transport: httpx.BaseTransport | None = None, retry_wait: float = 1.0):
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._model = model
        self._extra = dict(extra_body or {})
        self._retry_wait = retry_wait
        self._timeout = timeout
        self._http = httpx.Client(timeout=timeout, transport=transport,
                                  headers={"Authorization": f"Bearer {api_key}"})

    def chat(self, system: str, user: str, *, max_tokens: int, temperature: float = 0.2) -> str:
        body = {"model": self._model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_tokens": max_tokens, "temperature": temperature, **self._extra}
        try:
            return self._once(body)
        except LLMError as first:
            retryable = first.kind in ("timeout", "network") or first.status == 429 or (first.status or 0) >= 500
            if not retryable:
                raise
        time.sleep(self._retry_wait)
        return self._once(body)

    def _once(self, body: dict) -> str:
        # httpx's timeout is per read, and a busy server can send keep-alive blank lines for minutes,
        # so the response is read in pieces against one deadline for the whole call.
        deadline = time.monotonic() + self._timeout
        chunks = []
        try:
            with self._http.stream("POST", self._url, json=body) as response:
                if response.status_code != 200:
                    raise LLMError("http", response.status_code)
                for chunk in response.iter_bytes():
                    chunks.append(chunk)
                    if time.monotonic() > deadline:
                        raise LLMError("timeout")
        except httpx.TimeoutException:
            raise LLMError("timeout") from None
        except httpx.TransportError:
            raise LLMError("network") from None
        try:
            choice = json.loads(b"".join(chunks))["choices"][0]
            content = choice["message"]["content"]
        except (ValueError, LookupError, TypeError):
            raise LLMError("bad_response") from None
        if not isinstance(content, str) or not content.strip():
            raise LLMError("empty")
        content = content.strip()
        if choice.get("finish_reason") == "length":         # cut by max_tokens: end at the last whole sentence
            content = _whole_sentences(content)
        return content

    def close(self) -> None:
        self._http.close()
