"""Durable run checkpoints (`src/runs/checkpoint.ts`).

A checkpoint is server-owned execution state. Persist it privately and hand it
back to resume a failed run; never accept one from an end user.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from typing import Any, Literal, TypeVar

from pydantic import Field, TypeAdapter

from .base import CamelModel, Opt
from .types import ModelSnapshot, RunPlaceholders, RunTraceEntry

T = TypeVar("T")


class CompletedOperation(CamelModel):
    value: Any = None


class RunCheckpoint(CamelModel):
    version: Literal[1] = 1
    debate_id: str
    run_id: str
    started_at: str
    input_key: str
    completed: dict[str, CompletedOperation] = Field(default_factory=dict)
    snapshots: list[ModelSnapshot] = Field(default_factory=list)
    placeholders: RunPlaceholders = Field(default_factory=RunPlaceholders)
    trace: list[RunTraceEntry] = Field(default_factory=list)
    failed_step: str | None = Opt()


DebateCheckpoint = RunCheckpoint

CheckpointSink = Callable[[RunCheckpoint], Awaitable[None] | None]


class CheckpointMismatchError(ValueError):
    pass


_adapters: dict[Any, TypeAdapter] = {}


def _adapter(kind: Any) -> TypeAdapter:
    adapter = _adapters.get(kind)
    if adapter is None:
        adapter = TypeAdapter(kind)
        _adapters[kind] = adapter
    return adapter


class RunCheckpointJournal:
    """Records each completed operation so a retry replays it instead of re-running it."""

    def __init__(
        self, initial: RunCheckpoint, restored: RunCheckpoint | None = None, persist: CheckpointSink | None = None
    ):
        if restored is not None and (
            restored.version != 1 or restored.debate_id != initial.debate_id or restored.input_key != initial.input_key
        ):
            raise CheckpointMismatchError("This checkpoint belongs to a different debate or execution configuration.")
        self.state = (restored or initial).model_copy(deep=True)
        self.state.failed_step = None
        self._persist = persist
        # Steps can run concurrently; serialise saves so an older snapshot never
        # lands after a newer one.
        self._save_lock = asyncio.Lock()

    def has(self, key: str) -> bool:
        return key in self.state.completed

    async def _save(self) -> None:
        if self._persist is None:
            return
        async with self._save_lock:
            outcome = self._persist(self.state.model_copy(deep=True))
            if inspect.isawaitable(outcome):
                await outcome

    async def run(self, key: str, execute: Callable[[], Awaitable[T]], kind: Any) -> T:
        """Run (or replay) one operation. `kind` is the value's type, used to restore it from JSON."""
        adapter = _adapter(kind)
        if self.has(key):
            return adapter.validate_python(self.state.completed[key].value)
        try:
            value = await execute()
            self.state.completed[key] = CompletedOperation(value=adapter.dump_python(value, mode="json", by_alias=True))
            await self._save()
            return value
        except (Exception, asyncio.CancelledError):
            if self.state.failed_step is None:
                self.state.failed_step = key
            await self._save()
            raise
