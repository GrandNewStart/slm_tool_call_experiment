"""The three architectures behind one interface: `Arm.run(case) -> EpisodeResult`."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from slmtools import prompts
from slmtools.backend.llamacpp import ROUTER_SLOT, VALIDATOR_SLOT, CallStats, LlamaClient, to_chat
from slmtools.catalog.build import Catalog
from slmtools.catalog.coarse import coarse_block, full_json_block
from slmtools.catalog.retrieve import ToolIndex
from slmtools.parse import ParseResult, parse_output
from slmtools.types import Case, Message


@dataclass
class EpisodeResult:
    case_id: str
    arm: str
    final_raw: str
    final_parse_mode: str
    final_call: dict[str, Any] | None  # parsed contract object, or None
    router_raw: str | None = None
    router_parse_mode: str | None = None
    router_call: dict[str, Any] | None = None
    validator_raw: str | None = None
    candidates: list[str] | None = None  # Arm C: schemas shown to the validator
    lookup_path: str | None = None  # Arm C: draft | fuzzy | bm25_unknown | bm25_abstain | bm25_unparsed
    router_forced: bool | None = None  # oracle arms: continuation unparseable (passed raw) or off-decision (replaced)
    calls: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _dump(r: ParseResult) -> dict[str, Any] | None:
    return r.call.model_dump(exclude_none=True) if r.call else None


class Arm:
    id: str
    validator_prompt: str | None = None  # None = current prompts/; "v0" = archived prompts/v0/ (ablation)

    def __init__(self, client: LlamaClient, catalog: Catalog):
        self.client = client
        self.cat = catalog

    def run(self, case: Case) -> EpisodeResult:
        raise NotImplementedError

    def schemas(self, case: Case, names: list[str] | None = None) -> str:
        return full_json_block(self.cat[n] for n in (names if names is not None else case.tools))


class Monolithic(Arm):
    """Arm A: full JSON schemas + history, one forward pass."""

    def __init__(self, client, catalog, arm_id: str = "A"):
        super().__init__(client, catalog)
        self.id = arm_id

    def run(self, case: Case) -> EpisodeResult:
        t0 = time.perf_counter()
        system = prompts.arm_a_system(self.schemas(case))
        out = self.client.chat(to_chat(system, case.messages), ROUTER_SLOT, role="agent")
        r = parse_output(out.text)
        return EpisodeResult(case.id, self.id, out.text, r.mode, _dump(r), calls=[out.stats.to_dict()],
                             latency_ms=(time.perf_counter() - t0) * 1000)


class RouterValidator(Arm):
    """Shared router step for Arms B and C; subclasses choose the validator context.

    Diagnostic options (CONTEXT.md, "Diagnostic and Ablation Arms"):
    - `oracle_router`: the router's decision is forced to the gold one (the gold tool, or `none`) by a
      prefilled reply; it still writes the arguments, or the reason and task, itself (see oracle_route).
    - `validator_history` (B_hist, C_hist): the validator also sees the conversation history. C's candidate
      retrieval is unchanged (it still uses the draft and the latest user turn), so only the validator's input changes.
    """

    oracle_router: bool = False
    validator_history: bool = False

    def route(self, case: Case) -> tuple[str, ParseResult, CallStats | None, bool | None]:
        if self.oracle_router:
            return self.oracle_route(case)
        system = prompts.router_system(coarse_block(self.cat[n] for n in case.tools))
        out = self.client.chat(to_chat(system, case.messages), ROUTER_SLOT, role="router")
        return out.text, parse_output(out.text), out.stats, None

    def oracle_route(self, case: Case) -> tuple[str, ParseResult, CallStats | None, bool]:
        """Force the router's decision, not its wording.

        The prompt is the normal router prompt rendered by the server's chat template (as a normal chat
        request would be), followed directly by a prefix of the reply; it is sent to the raw /completion
        endpoint so nothing is inserted between the two. Prefixes:
          gold call: {"status": "call", "tool": "<gold>", "arguments":      -> the router drafts the arguments
          gold none: {"status": "none", "tool": null, "arguments": null, "reason": "   -> it writes reason/task
        (The call prefix stops before "{": ending on a lone "{" made models close it at once, since
        tokenizers merge '{"'.) `router_forced` is set when the continuation does not parse (the raw text is
        then passed on, as for any unparseable router output) or parses into a different decision (a minimal
        draft with the forced decision is substituted).
        """
        if case.gold.status == "call":
            prefix = '{"status": "call", "tool": ' + json.dumps(case.gold.tool) + ', "arguments":'
        else:
            prefix = '{"status": "none", "tool": null, "arguments": null, "reason": "'
        system = prompts.router_system(coarse_block(self.cat[n] for n in case.tools))
        prompt = self.client.apply_template(to_chat(system, case.messages)) + prefix
        out = self.client.complete(prompt, ROUTER_SLOT, role="router")
        text = prefix + out.text
        r = parse_output(text)
        if r.call is None:
            # Unparseable continuation (e.g. the router argued until max_tokens): handled exactly like
            # unparseable router output in the normal pipeline -- the raw text is the validator's draft.
            return text, r, out.stats, True
        if case.gold.status == "call":
            if r.call and r.call.status == "call" and r.call.tool == case.gold.tool:
                return text, r, out.stats, False
            args = r.call.arguments if r.call and r.call.arguments else {}
            forced = {"status": "call", "tool": case.gold.tool, "arguments": args}
        else:
            if r.call and r.call.status == "none":
                return text, r, out.stats, False
            forced = {"status": "none", "tool": None, "arguments": None, "reason": "",
                      "task": case.latest_user_turn}
        return text, parse_output(json.dumps(forced)), out.stats, True

    def validator_system(self, case: Case, router: ParseResult) -> tuple[str, list[str] | None, str | None]:
        raise NotImplementedError

    def run(self, case: Case) -> EpisodeResult:
        t0 = time.perf_counter()
        router_text, rp, rstats, forced = self.route(case)
        system, candidates, path = self.validator_system(case, rp)
        # The validator always runs, including on router abstentions (abstention -> search) and on
        # unparseable router output (raw text is passed as the draft).
        draft = json.dumps(rp.call.model_dump(exclude_none=True)) if rp.call else router_text
        user = Message(role="user", content=prompts.validator_user(case.latest_user_turn, draft))
        # History goes after the system prompt, so the full-schema prefix stays cacheable.
        messages = case.messages[:-1] + [user] if self.validator_history else [user]
        vout = self.client.chat(to_chat(system, messages), VALIDATOR_SLOT, role="validator")
        vp = parse_output(vout.text)
        return EpisodeResult(
            case.id, self.id, vout.text, vp.mode, _dump(vp),
            router_raw=router_text, router_parse_mode=rp.mode, router_call=_dump(rp),
            validator_raw=vout.text, candidates=candidates, lookup_path=path, router_forced=forced,
            calls=[s.to_dict() for s in (rstats, vout.stats) if s is not None],
            latency_ms=(time.perf_counter() - t0) * 1000,
        )


class StatelessFull(RouterValidator):
    """Arm B: validator sees ALL full schemas (static prefix, cached in the validator slot)."""

    id = "B"

    def validator_system(self, case, router):
        return prompts.validator_b_system(self.schemas(case), self.validator_prompt), None, None


class LazyLoaded(RouterValidator):
    """Arm C: validator sees the drafted tool's schema + top-k neighbors (or top-m on abstention)."""

    def __init__(self, client, catalog, k: int, abstention_top_m: int = 3, fuzzy_cutoff: float = 80.0,
                 arm_id: str | None = None):
        super().__init__(client, catalog)
        self.k, self.m, self.cutoff = k, abstention_top_m, fuzzy_cutoff
        self.id = arm_id or f"C_k{k}"

    def candidates(self, case: Case, router: ParseResult) -> tuple[list[str], str]:
        index = ToolIndex([self.cat[n] for n in case.tools])
        call = router.call
        if call is None:
            return index.search(case.latest_user_turn, 1 + self.k), "bm25_unparsed"
        if call.status != "call":
            query = f"{call.task or ''} {case.latest_user_turn}"
            return index.search(query, self.m), "bm25_abstain"
        if call.tool in index.names:
            return [call.tool] + index.neighbors(call.tool, self.k), "draft"
        resolved = index.resolve_name(call.tool, self.cutoff)
        if resolved:
            return [resolved] + index.neighbors(resolved, self.k), "fuzzy"
        query = f"{call.tool} {' '.join(call.arguments or {})} {case.latest_user_turn}"
        return index.search(query, 1 + self.k), "bm25_unknown"

    def validator_system(self, case, router):
        names, path = self.candidates(case, router)
        return prompts.validator_c_system(self.schemas(case, names), self.validator_prompt), names, path


def make_arm(spec: dict[str, Any], client: LlamaClient, catalog: Catalog, lazy_cfg: dict[str, Any]) -> Arm:
    kind = spec["kind"]
    if kind == "monolithic":
        arm: Arm = Monolithic(client, catalog, spec["id"])
    elif kind == "stateless_full":
        arm = StatelessFull(client, catalog)
        arm.id = spec["id"]
    elif kind == "lazy":
        arm = LazyLoaded(client, catalog, k=spec["k"], abstention_top_m=lazy_cfg["abstention_top_m"],
                         fuzzy_cutoff=lazy_cfg["unknown_tool_fuzzy_cutoff"], arm_id=spec["id"])
    else:
        raise ValueError(f"unknown arm kind {kind}")
    arm.validator_prompt = spec.get("validator_prompt")
    if spec.get("validator_history"):
        if kind == "monolithic":
            raise ValueError("validator_history needs a validator (Arms B/C)")
        if arm.validator_prompt is None:
            arm.validator_prompt = "hist"
    if spec.get("oracle_router"):
        if kind == "monolithic":
            raise ValueError("oracle_router needs a router (Arms B/C)")
    if isinstance(arm, RouterValidator):
        arm.validator_history = bool(spec.get("validator_history"))
        arm.oracle_router = bool(spec.get("oracle_router"))
    return arm
