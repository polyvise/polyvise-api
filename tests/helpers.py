"""Shared test doubles (imported by test modules)."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from typing import Any

import httpx

from polyvise_api.core.search import EvidenceCollectionResult
from polyvise_api.core.types import EvidenceSource


class FakeHttp:
    """Stands in for `fetch`: records every request and answers from a handler or a queue."""

    def __init__(self, handler: Callable[[httpx.Request], Any] | list[Any] | None = None):
        self.requests: list[httpx.Request] = []
        self._queue: list[Any] | None = list(handler) if isinstance(handler, list) else None
        self._handler = handler if callable(handler) else None
        self.transport = httpx.MockTransport(self._handle)

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self._queue is not None:
            item = self._queue.pop(0) if len(self._queue) > 1 else self._queue[0]
            response = item(request) if callable(item) else item
        else:
            assert self._handler is not None
            response = self._handler(request)
        if inspect.isawaitable(response):
            response = await response
        return response

    @property
    def calls(self) -> int:
        return len(self.requests)

    def body(self, index: int) -> dict[str, Any]:
        return json.loads(self.requests[index].content)

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(request.content) for request in self.requests]


def reply(content: str, finish_reason: str = "stop", usage: dict | None = None) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"finish_reason": finish_reason, "message": {"content": content}}],
            "usage": usage if usage is not None else {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.01},
        },
    )


def error_response(status: int, message: str = "unavailable", headers: dict | None = None) -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": message}}, headers=headers or {})


def role_of(request: httpx.Request) -> str:
    """The `Role:` line OpenRouterLlmProvider writes into the user message."""
    content = json.loads(request.content)["messages"][1]["content"]
    return content.split("\n", 1)[0].removeprefix("Role: ")


def fallback_reply(request: httpx.Request) -> httpx.Response:
    """Answer with the draft JSON from the prompt, like the mock provider would."""
    content = json.loads(request.content)["messages"][1]["content"]
    draft = content.split("Draft context JSON:\n", 1)[1]
    try:
        prompt = json.loads(draft)
        data = prompt.get("draftJsonToImprove", prompt)
    except ValueError:
        shape = draft.split("SHAPE TO MATCH (content is placeholder, structure is not):\n", 1)[1].split("\n", 1)[0]
        data = json.loads(shape)
    return reply(json.dumps(data))


class FakeEvidence:
    """Replaces `collectEvidenceWithDiagnostics` (the TS tests' `vi.mock`)."""

    def __init__(self, sources: list[dict] | None = None):
        self.sources = sources if sources is not None else []
        self.calls = 0
        self.fail_next: list[Exception] = []

    async def __call__(self, subject: str, topic_kind: str, config: Any) -> EvidenceCollectionResult:
        self.calls += 1
        if self.fail_next:
            raise self.fail_next.pop(0)
        return EvidenceCollectionResult(sources=[EvidenceSource.model_validate(source) for source in self.sources])


RECESS_SOURCE = {
    "id": "source",
    "title": "Recess",
    "url": "https://example.edu/recess",
    "publisher": "School",
    "snippet": "A break can help attention.",
    "quality": "expert",
    "retrievedVia": "tavily",
    "status": "accepted",
}
