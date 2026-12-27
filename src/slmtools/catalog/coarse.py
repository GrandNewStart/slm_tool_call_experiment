"""Coarse schema lines: `<tool_name>(<arg1>*, <arg2>, ...) | <1-line intent, max 12 words>`."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable

from slmtools.types import ToolSchema

MAX_INTENT_WORDS = 12


def intent_text(tool: ToolSchema) -> str:
    text = tool.intent or tool.description
    # First sentence only, whitespace-normalized.
    text = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
    text = re.sub(r"\s+", " ", text).rstrip(".")
    words = text.split(" ")
    return " ".join(words[:MAX_INTENT_WORDS])


def coarse_line(tool: ToolSchema) -> str:
    props = list(tool.parameters.get("properties", {}).keys())
    required = [p for p in tool.parameters.get("required", []) if p in props]
    optional = [p for p in props if p not in required]
    args = [f"{p}*" for p in required] + optional
    return f"{tool.name}({', '.join(args)}) | {intent_text(tool)}"


def coarse_block(tools: Iterable[ToolSchema]) -> str:
    return "\n".join(coarse_line(t) for t in tools)


def full_json_block(tools: Iterable[ToolSchema]) -> str:
    """Full schemas, one compact JSON object per line.

    Compact (not indented) JSON is used deliberately: indentation would inflate the
    baseline and overstate the coarse-format token reduction.
    """
    return "\n".join(json.dumps(t.full_json(), ensure_ascii=False, separators=(", ", ": ")) for t in tools)
