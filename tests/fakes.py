"""In-memory OpenAI-compatible server for tests that need no GPU and no network.

``FakeServer.client()`` returns a real ``openai.OpenAI`` whose HTTP transport is a mock transport,
so the SDK still builds every request and parses every response. Only the server is fake. It
answers the two vLLM endpoints the project uses, and like vLLM it returns the extra fields only
when the request asks for them:

- ``POST /v1/chat/completions``: ``n`` replies from ``respond(model, prompt)`` with a finish
  reason, plus prompt and sampled token ids when ``return_token_ids`` is set.
- ``POST /v1/completions``: ``prompt_logprobs`` for a token-id prompt when that field is set; the
  KL estimate rescores each rewrite this way under the policy and the reference.

Each reply is tokenized as one token per whitespace-separated word, with token ids 0, 1, 2, ...
Model ``name`` gives every token the log-probability ``logprob.get(name, DEFAULT_LOGPROB)``, so a
test can predict KL estimates exactly: a k-word rewrite from policy P has log-ratio
k * (logprob[P] - logprob[R]) against reference R.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import count
from typing import Any

import openai

# openai 3.x sends requests through httpx2; older releases, as in some vendor images, use httpx.
http: Any = importlib.import_module(
    "httpx2" if int(openai.__version__.split(".", maxsplit=1)[0]) >= 3 else "httpx"
)

PROMPT_IDS = [101, 102, 103]  # token ids the fake reports for every chat prompt
DEFAULT_LOGPROB = -1.0

Responder = Callable[[str, str], str]  # (model name, last user message) -> reply text


def echo_model(model: str, _prompt: str) -> str:
    """Default responder: reply with the model name, so tests can tell models apart."""
    return f"Rewrite from {model}."


@dataclass
class FakeServer:
    """Configurable fake of a vLLM OpenAI-compatible server; see the module docstring."""

    respond: Responder = echo_model
    finish_reason: str = "stop"
    logprob: dict[str, float] = field(default_factory=dict)  # model -> per-token log-probability
    ignores_token_ids: bool = False  # simulate a server without return_token_ids support
    requests: list[dict[str, Any]] = field(default_factory=list)  # every JSON body received
    _ids: count[int] = field(default_factory=count)

    def client(self) -> openai.OpenAI:
        """A real OpenAI client wired to this fake (no retries, so failures surface at once)."""
        return openai.OpenAI(
            base_url="http://fake/v1",
            api_key="EMPTY",
            max_retries=0,
            http_client=http.Client(transport=http.MockTransport(self._handle)),
        )

    def _handle(self, request: Any) -> Any:
        body: dict[str, Any] = json.loads(request.content)
        self.requests.append(body)
        if request.url.path.endswith("/chat/completions"):
            return http.Response(200, json=self._chat(body))
        if request.url.path.endswith("/completions"):
            return http.Response(200, json=self._rescore(body))
        return http.Response(404, json={"error": {"message": f"no route {request.url.path}"}})

    def _chat(self, body: dict[str, Any]) -> dict[str, Any]:
        prompt = body["messages"][-1]["content"]
        with_ids = bool(body.get("return_token_ids")) and not self.ignores_token_ids
        choices = []
        for i in range(body.get("n") or 1):
            text = self.respond(body["model"], prompt)
            choice = {
                "index": i,
                "message": {"role": "assistant", "content": text},
                "finish_reason": self.finish_reason,
            }
            if with_ids:
                choice["token_ids"] = list(range(len(text.split())))
            choices.append(choice)
        reply = {
            "id": f"chatcmpl-{next(self._ids)}",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": choices,
        }
        return reply | {"prompt_token_ids": PROMPT_IDS} if with_ids else reply

    def _rescore(self, body: dict[str, Any]) -> dict[str, Any]:
        choice: dict[str, Any] = {"index": 0, "text": "", "finish_reason": "length"}
        if body.get("prompt_logprobs") is not None:
            logprob = self.logprob.get(body["model"], DEFAULT_LOGPROB)
            per_pos: list[Any] = [None]  # vLLM gives no logprob for the first prompt token
            per_pos += [{str(tok): {"logprob": logprob}} for tok in body["prompt"][1:]]
            choice["prompt_logprobs"] = per_pos
        return {
            "id": f"cmpl-{next(self._ids)}",
            "object": "text_completion",
            "created": 0,
            "model": body["model"],
            "choices": [choice],
        }
