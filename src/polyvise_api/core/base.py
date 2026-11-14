"""Shared Pydantic plumbing.

Every wire model uses camelCase field names so the JSON this service speaks is
byte-compatible with the TypeScript `@polyvise/core` contracts that
polyvise-ai and debatefrog already consume. Python code uses snake_case.

TypeScript distinguishes `undefined` (key absent) from `null`. Optional fields
here default to ``None`` and are *omitted* when serialized, which reproduces
`undefined`. Fields that TypeScript types as `T | null` are declared without a
default and therefore always serialize, including as ``null``.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


def _is_none(value: Any) -> bool:
    return value is None


def Opt(default: Any = None, **kwargs: Any) -> Any:  # noqa: N802 - reads like a type
    """An optional field that is omitted from output when unset (TS `undefined`)."""
    return Field(default=default, exclude_if=_is_none, **kwargs)


class CamelModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel,
        validate_by_name=True,
        validate_by_alias=True,
        serialize_by_alias=True,
        extra="ignore",
    )

    def dump(self) -> dict[str, Any]:
        """JSON-compatible dict with camelCase keys, as the TS library would emit."""
        return self.model_dump(mode="json", by_alias=True)


def js_stringify(value: Any, indent: int | None = None) -> str:
    """`JSON.stringify` equivalent for prompts and keys.

    Pydantic models are dumped with their wire (camelCase) names first.
    """
    return json.dumps(
        to_jsonable(value),
        ensure_ascii=False,
        indent=indent,
        separators=None if indent else (",", ":"),
    )


def to_jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", by_alias=True)
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def prune_undefined(value: Any) -> Any:
    """Drop ``None`` values from dicts, recursively — JSON.stringify drops `undefined`."""
    if isinstance(value, dict):
        return {key: prune_undefined(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [prune_undefined(item) for item in value]
    return value
