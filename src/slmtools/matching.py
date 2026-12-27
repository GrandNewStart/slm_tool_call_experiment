"""Argument matching between a predicted call and a gold call (BFCL-style, schema-aware).

Gold argument values may be literals or matcher objects:
  {"$any": [v1, v2, ...]}   any alternative matches
  {"$contains": [s1, ...]}  string contains every substring (case-insensitive)
  {"$exact": v}             exact equality (no string normalization)
  {"$free": true}           anything, or absent
  {"$optional": v}          absent, or matches v

Rules for literals:
  - strings whose schema has an `enum`: exact (enum casing is a repair target);
    other strings: case-insensitive, whitespace-collapsed, trailing punctuation ignored;
  - numbers: numeric equality (65 == 65.0); booleans are not numbers;
  - arrays: order-insensitive multiset comparison of elements;
  - objects: recursive, with the same rules for missing/extra keys.
Missing gold keys fail unless $free/$optional. Extra predicted keys pass only if they equal the
schema default for that parameter, or are empty (null, "", [], {}) -- an empty optional argument has
the same effect as leaving it out.
"""

from __future__ import annotations

import re
from typing import Any

_MISSING = object()


def _norm_str(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().casefold()).rstrip(".!")


def _is_matcher(g: Any) -> bool:
    return isinstance(g, dict) and len(g) == 1 and next(iter(g)).startswith("$")


def value_matches(pred: Any, gold: Any, schema: dict[str, Any] | None = None) -> bool:
    schema = schema or {}
    if _is_matcher(gold):
        (op, arg), = gold.items()
        if op == "$any":
            return any(value_matches(pred, alt, schema) for alt in arg)
        if op == "$contains":
            return isinstance(pred, str) and all(_norm_str(s) in _norm_str(pred) for s in arg)
        if op == "$exact":
            return type(pred) is type(arg) and pred == arg
        if op == "$free":
            return True
        if op == "$optional":
            return value_matches(pred, arg, schema)
        raise ValueError(f"unknown matcher {op}")
    if isinstance(gold, bool) or isinstance(pred, bool):
        return isinstance(gold, bool) and isinstance(pred, bool) and pred == gold
    if isinstance(gold, (int, float)):
        return isinstance(pred, (int, float)) and abs(pred - gold) < 1e-9
    if isinstance(gold, str):
        if not isinstance(pred, str):
            return False
        return pred == gold if "enum" in schema else _norm_str(pred) == _norm_str(gold)
    if isinstance(gold, list):
        if not isinstance(pred, list) or len(pred) != len(gold):
            return False
        item_schema = schema.get("items", {}) if isinstance(schema.get("items"), dict) else {}
        remaining = list(pred)
        for g in gold:
            for i, p in enumerate(remaining):
                if value_matches(p, g, item_schema):
                    del remaining[i]
                    break
            else:
                return False
        return True
    if isinstance(gold, dict):
        if not isinstance(pred, dict):
            return False
        return not args_mismatches(pred, gold, schema)
    return pred == gold


def args_mismatches(pred: dict[str, Any], gold: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    """Names of arguments that do not match; empty list means the arguments match."""
    props = schema.get("properties", {}) if isinstance(schema, dict) else {}
    bad = []
    for key, g in gold.items():
        p = pred.get(key, _MISSING)
        if p is _MISSING:
            if _is_matcher(g) and next(iter(g)) in ("$free", "$optional"):
                continue
            bad.append(key)
        elif not value_matches(p, g, props.get(key, {})):
            bad.append(key)
    for key, p in pred.items():
        if key in gold:
            continue
        prop = props.get(key)
        if prop is not None and p in (None, "", [], {}) and not isinstance(p, bool):
            continue
        if prop is None or "default" not in prop or not value_matches(p, prop["default"], prop):
            bad.append(key)
    return bad


def resolve_example(gold: Any) -> Any:
    """A concrete value satisfying a gold spec (first alternative), for schema validation of golds."""
    if _is_matcher(gold):
        (op, arg), = gold.items()
        if op == "$any":
            return resolve_example(arg[0])
        if op == "$contains":
            return " ".join(arg)
        if op in ("$exact", "$optional"):
            return resolve_example(arg)
        if op == "$free":
            return _MISSING
    if isinstance(gold, list):
        return [resolve_example(g) for g in gold]
    if isinstance(gold, dict):
        out = {k: resolve_example(v) for k, v in gold.items()}
        return {k: v for k, v in out.items() if v is not _MISSING}
    return gold
