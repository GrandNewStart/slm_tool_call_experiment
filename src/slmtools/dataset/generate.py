"""Expand hand-written anchor specs into the crossed case matrix.

Each anchor spec (data/specs/anchors.yaml) defines one request per task type around a gold tool.
Every request is crossed over all (N, density, T) cells, so differences between cells come from
the toolbox and history, not from the request wording.

History construction (T user turns in total, the last one is scored):
- arg_repair with T > 1: turn 1 is the `setup` turn, turns 2..T-1 are filler turns, turn T is `final`.
  With T == 1 the single message `one_turn` carries both the setup and the correction.
- all other task types: turns 1..T-1 are filler turns.
Filler turns ("tool noise") are user requests with a gold assistant tool call and a tool result,
drawn from data/specs/fillers.yaml for tools that are in the case's toolbox (never the gold or trap tool).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

import yaml

from slmtools.catalog.build import Catalog
from slmtools.types import Case, Message, ToolCall

TASK_TYPES = ("single", "near_miss", "arg_repair", "abstention")
_PLACEHOLDER = re.compile(r"\{(\w+)\}")


def _seed(*parts: Any) -> int:
    return int(hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:12], 16)


def fill(template: Any, slots: dict[str, Any]) -> Any:
    """Substitute {slot} placeholders. A string that is exactly one placeholder keeps the slot's type."""
    if isinstance(template, str):
        m = _PLACEHOLDER.fullmatch(template)
        if m:
            return slots[m.group(1)]
        return _PLACEHOLDER.sub(lambda m: str(slots[m.group(1)]), template)
    if isinstance(template, list):
        return [fill(x, slots) for x in template]
    if isinstance(template, dict):
        return {fill(k, slots): fill(v, slots) for k, v in template.items()}
    return template


def draw_slots(filler: dict, rng: random.Random) -> dict[str, Any]:
    """Independent `slots` are drawn separately; `rows` keep paired values together (e.g. company + ticker)."""
    slots = {name: rng.choice(values) for name, values in filler.get("slots", {}).items()}
    if filler.get("rows"):
        slots.update(rng.choice(filler["rows"]))
    return slots


def call_json(tool: str | None, arguments: dict | None, status: str = "call", reason: str | None = None) -> str:
    if status == "call":
        return json.dumps({"status": "call", "tool": tool, "arguments": arguments})
    return json.dumps({"status": "none", "tool": None, "arguments": None, "reason": reason})


class Generator:
    def __init__(self, catalog: Catalog, anchors: list[dict], fillers: dict[str, list[dict]], seed: int):
        self.cat = catalog
        self.anchors = anchors
        self.fillers = [dict(f, family=fam) for fam, fs in fillers.items() for f in fs]
        self.filler_tools = sorted({f["tool"] for f in self.fillers})
        self.seed = seed

    @classmethod
    def from_files(cls, catalog: Catalog, spec_dir: Path, seed: int, anchors_file: str = "anchors.yaml") -> "Generator":
        anchors = yaml.safe_load((spec_dir / anchors_file).read_text())
        fillers = yaml.safe_load((spec_dir / "fillers.yaml").read_text())
        return cls(catalog, anchors, fillers, seed)

    # ------------------------------------------------------------------ toolbox

    def toolbox_for(self, anchor: dict, task: str, n: int, density: str) -> list[str]:
        spec = anchor[task]
        required = [spec["trap"]] if task == "near_miss" and density == "high" else []
        excluded = list(anchor.get("abstention", {}).get("exclude", [])) if task == "abstention" else []
        return self.cat.toolbox(anchor["tool"], density, n, self.seed, required=required, excluded=excluded,
                                preferred=self.filler_tools)

    # ------------------------------------------------------------------ history

    def filler_turns(self, k: int, toolbox: list[str], avoid: set[str], rng: random.Random) -> list[Message]:
        pool = [f for f in self.fillers if f["tool"] in toolbox and f["tool"] not in avoid]
        if k and not pool:
            raise ValueError(f"no filler available for toolbox (avoid={avoid})")
        msgs: list[Message] = []
        last = None
        for _ in range(k):
            choices = [f for f in pool if f is not last] or pool
            f = rng.choice(choices)
            last = f
            slots = draw_slots(f, rng)
            args = fill(f.get("args", {}), slots)
            msgs += [
                Message(role="user", content=fill(f["request"], slots)),
                Message(role="assistant", content=call_json(f["tool"], args)),
                Message(role="tool", tool_name=f["tool"], content=json.dumps(fill(f["result"], slots))),
            ]
        return msgs

    def build_case(self, anchor: dict, task: str, n: int, density: str, t: int) -> Case:
        spec = anchor[task]
        toolbox = self.toolbox_for(anchor, task, n, density)
        rng = random.Random(_seed(self.seed, anchor["id"], task, n, density, t))
        avoid = {anchor["tool"]} | ({spec["trap"]} if task == "near_miss" else set())
        msgs: list[Message] = []
        if task == "arg_repair" and t > 1:
            msgs.append(Message(role="user", content=spec["setup"]))
            reply = spec.get("setup_reply")
            if reply and reply.get("tool"):
                msgs.append(Message(role="assistant", content=call_json(reply["tool"], reply["arguments"])))
                msgs.append(Message(role="tool", tool_name=reply["tool"], content=json.dumps(reply["result"])))
            else:
                reason = (reply or {}).get("reason", "Waiting for the remaining details before acting.")
                msgs.append(Message(role="assistant", content=call_json(None, None, "none", reason)))
            msgs += self.filler_turns(t - 2, toolbox, avoid, rng)
            msgs.append(Message(role="user", content=spec["final"]))
        else:
            msgs += self.filler_turns(t - 1, toolbox, avoid, rng)
            text = spec["one_turn"] if task == "arg_repair" else spec["request"]
            msgs.append(Message(role="user", content=text))

        if task == "abstention":
            gold = ToolCall(status="none")
            alts: list[ToolCall] = []
        else:
            gold = ToolCall(status="call", tool=spec.get("tool", anchor["tool"]), arguments=spec["args"])
            alts = [ToolCall(status="call", tool=a["tool"], arguments=a["args"]) for a in spec.get("alt", [])]
        toolbox_id = hashlib.sha256("\n".join(toolbox).encode()).hexdigest()[:12]
        return Case(
            id=f"{anchor['id']}-{task}-{density}-n{n}-t{t}", task_type=task, n=n, density=density, t=t,
            tools=toolbox, messages=msgs, gold=gold, alt_gold=alts, anchor=anchor["id"], toolbox_id=toolbox_id,
            meta={k: v for k, v in spec.items() if k in ("trap", "repairs", "exclude", "history_dependent")}
            | ({"lure": anchor["tool"]} if task == "abstention" else {}),
        )

    def generate(self, tool_counts, densities, lengths, task_types=TASK_TYPES, rotate_t: bool = False) -> list[Case]:
        """Full crossing, or with rotate_t one conversation length per anchor (N x density stay within-anchor).

        Anchors are listed by family, so cycling through the file spreads each length over the families.
        """
        return [self.build_case(a, task, n, d, t)
                for i, a in enumerate(self.anchors) for task in task_types
                for n in tool_counts for d in densities
                for t in ([lengths[i % len(lengths)]] if rotate_t else lengths)]
