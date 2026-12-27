"""Automatic validity checks for specs and generated cases. Returns human-readable problems."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from jsonschema import Draft202012Validator

from slmtools.catalog.build import Catalog
from slmtools.dataset.generate import Generator, fill
from slmtools.matching import resolve_example
from slmtools.parse import parse_output
from slmtools.types import Case


def schema_errors(catalog: Catalog, tool: str, args: dict[str, Any]) -> list[str]:
    if tool not in catalog.tools:
        return [f"unknown tool {tool}"]
    v = Draft202012Validator(catalog[tool].parameters)
    return [f"{tool}: {e.message}" for e in v.iter_errors(args)]


def check_specs(gen: Generator) -> list[str]:
    cat, problems = gen.cat, []
    ids = Counter(a["id"] for a in gen.anchors)
    problems += [f"duplicate anchor id {i}" for i, c in ids.items() if c > 1]
    for a in gen.anchors:
        aid, tool = a["id"], a["tool"]
        if tool not in cat.tools:
            problems.append(f"{aid}: unknown tool {tool}")
            continue
        for task in ("single", "near_miss", "arg_repair"):
            spec = a[task]
            gold_tool = spec.get("tool", tool)
            problems += [f"{aid}/{task}: {e}" for e in schema_errors(cat, gold_tool, resolve_example(spec["args"]))]
            for alt in spec.get("alt", []):
                problems += [f"{aid}/{task} alt: {e}" for e in schema_errors(cat, alt["tool"], resolve_example(alt["args"]))]
        trap = a["near_miss"]["trap"]
        if trap not in cat.tools:
            problems.append(f"{aid}: unknown trap {trap}")
        elif cat[trap].family != cat[tool].family:
            problems.append(f"{aid}: trap {trap} is not a sibling of {tool}")
        ar = a["arg_repair"]
        for key in ("one_turn", "setup", "final"):
            if not ar.get(key):
                problems.append(f"{aid}/arg_repair: missing {key}")
        reply = ar.get("setup_reply")
        if reply and reply.get("tool"):
            problems += [f"{aid}/setup_reply: {e}" for e in schema_errors(cat, reply["tool"], reply["arguments"])]
        for ex in a["abstention"].get("exclude", []):
            if ex not in cat.tools:
                problems.append(f"{aid}/abstention: unknown excluded tool {ex}")
    for f in gen.fillers:
        slot_values = f.get("slots", {})
        rows = f.get("rows") or [{}]
        width = max([len(v) for v in slot_values.values()] + [len(rows)])
        for i in range(width):  # every slot value and every row is used at least once
            slots = {k: v[i % len(v)] for k, v in slot_values.items()} | rows[i % len(rows)]
            problems += [f"filler {f['tool']}: {e}" for e in schema_errors(cat, f["tool"], fill(f.get("args", {}), slots))]
    return problems


def check_case(case: Case, catalog: Catalog) -> list[str]:
    p = []
    roles = [m.role for m in case.messages]
    if roles[-1] != "user":
        p.append("last message is not a user turn")
    if sum(r == "user" for r in roles) != case.t:
        p.append(f"expected {case.t} user turns, got {sum(r == 'user' for r in roles)}")
    if len(case.tools) != case.n or len(set(case.tools)) != case.n:
        p.append("toolbox size mismatch or duplicates")
    if case.gold.status == "call" and case.gold.tool not in case.tools:
        p.append(f"gold tool {case.gold.tool} not in toolbox")
    if case.task_type == "abstention" and case.meta.get("lure") not in case.tools:
        p.append(f"lure {case.meta.get('lure')} not in toolbox")
    trap = case.meta.get("trap")
    if trap and case.density == "high" and trap not in case.tools:
        p.append(f"trap {trap} missing from HIGH toolbox")
    for ex in case.meta.get("exclude", []):
        if ex in case.tools:
            p.append(f"excluded tool {ex} present")
    for m in case.messages:
        if re.search(r"\{[a-z_]+\}", m.content):
            p.append(f"unfilled placeholder in {m.role} turn: {m.content[:60]}")
        if m.role == "assistant":
            r = parse_output(m.content)
            if not r.contract_ok:
                p.append(f"history assistant turn violates contract: {m.content[:60]}")
            elif r.call.status == "call" and r.call.tool not in case.tools:
                p.append(f"history calls {r.call.tool}, not in toolbox")
        if m.role == "tool":
            json.loads(m.content)
    return [f"{case.id}: {x}" for x in p]
