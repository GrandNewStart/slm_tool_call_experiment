"""Parse model output into the output contract.

Parsing is deliberately two-level so `invalid_json` is reported honestly:
- strict:  the whole output (whitespace-trimmed) is one JSON object.
- lenient: a JSON object was recovered after stripping markdown fences or surrounding text.
- failed:  no JSON object could be recovered.
Both strict and lenient results are scored; `parse_mode` is logged so a strict-only
analysis is possible.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

from slmtools.types import ToolCall

ParseMode = Literal["strict", "lenient", "failed"]

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass
class ParseResult:
    call: ToolCall | None
    mode: ParseMode
    contract_ok: bool  # parsed AND satisfies the output contract
    error: str | None = None


def _first_json_object(text: str) -> Any | None:
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text, i)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


def _contract(obj: dict[str, Any]) -> tuple[ToolCall | None, str | None]:
    status = obj.get("status")
    if status not in ("call", "none", "reject"):
        return None, f"bad status: {status!r}"
    if status == "call":
        if not isinstance(obj.get("tool"), str) or not obj["tool"]:
            return None, "call without tool name"
        args = obj.get("arguments")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return None, "arguments is not an object"
        return ToolCall(status="call", tool=obj["tool"], arguments=args), None
    return ToolCall(status=status, reason=_str_or_none(obj.get("reason")), task=_str_or_none(obj.get("task"))), None


def _str_or_none(v: Any) -> str | None:
    return v if isinstance(v, str) else None


def parse_output(text: str) -> ParseResult:
    stripped = text.strip()
    mode: ParseMode
    try:
        obj = json.loads(stripped)
        mode = "strict" if isinstance(obj, dict) else "failed"
        if mode == "failed":
            obj = None
    except json.JSONDecodeError:
        obj = None
        mode = "failed"
    if obj is None:
        obj = _first_json_object(_FENCE.sub("", stripped))
        if obj is None:
            return ParseResult(None, "failed", False, "no JSON object found")
        mode = "lenient"
    call, err = _contract(obj)
    return ParseResult(call, mode, call is not None, err)
