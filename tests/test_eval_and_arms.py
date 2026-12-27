"""Scorer branches, Arm C retrieval paths, chat mapping, and a mock-backend end-to-end run."""

import json
from pathlib import Path

import httpx
import pandas as pd
import pytest

from slmtools.arms.base import LazyLoaded, Monolithic, StatelessFull
from slmtools.backend.llamacpp import LlamaClient, to_chat
from slmtools.catalog.build import Catalog
from slmtools.catalog.retrieve import ToolIndex
from slmtools.dataset.generate import Generator
from slmtools.eval_harness import aggregate, outcome, score
from slmtools.matching import resolve_example
from slmtools.parse import parse_output
from slmtools.runner import Runner
from slmtools.types import Message

ROOT = Path(__file__).resolve().parents[1]
CAT = ROOT / "data" / "catalog" / "catalog.jsonl"
pytestmark = pytest.mark.skipif(not CAT.exists(), reason="catalog not built")


@pytest.fixture(scope="module")
def cat():
    return Catalog.load(CAT)


@pytest.fixture(scope="module")
def gen(cat):
    return Generator.from_files(cat, ROOT / "data" / "specs", seed=3)


def case(gen, anchor_id, task, n=25, density="high", t=1):
    a = next(x for x in gen.anchors if x["id"] == anchor_id)
    return gen.build_case(a, task, n, density, t)


# ----------------------------------------------------------------------------- scorer

def test_outcome_labels(gen, cat):
    c = case(gen, "ticket_create", "single")
    good = {"status": "call", "tool": "create_ticket", "arguments": {"title": "Laptop battery swelling", "priority": 4}}
    assert outcome(good, c, cat)["label"] == "correct"
    assert outcome(None, c, cat)["label"] == "invalid_json"
    assert outcome({"status": "none"}, c, cat)["label"] == "false_negative_call"
    assert outcome({"status": "reject"}, c, cat)["label"] == "false_negative_call"
    assert outcome({**good, "tool": "edit_ticket"}, c, cat)["label"] == "wrong_tool"
    assert outcome({**good, "arguments": {"title": "Laptop battery swelling", "priority": "4"}}, c, cat)["label"] == "schema_error"
    assert outcome({**good, "arguments": {"title": "Laptop battery swelling", "priority": 3}}, c, cat)["label"] == "arg_value_mismatch"
    assert outcome({**good, "tool": "not_a_tool"}, c, cat)["label"] == "wrong_tool"
    ab = case(gen, "ticket_create", "abstention")
    assert outcome({"status": "reject", "reason": "x"}, ab, cat)["label"] == "correct"
    assert outcome(good, ab, cat)["label"] == "false_positive_call"


# ----------------------------------------------------------------------------- retrieval / Arm C

def test_tool_index_paths(gen, cat):
    c = case(gen, "air_search", "near_miss", n=25, density="high")
    idx = ToolIndex([cat[n] for n in c.tools])
    assert "search_onestop_flight" in idx.neighbors("search_direct_flight", 2)
    assert idx.resolve_name("search_direct_flights", 80) == "search_direct_flight"
    assert idx.resolve_name("totally_unrelated", 80) is None
    assert "search_direct_flight" in idx.search("find nonstop direct flights between two airports on a date", 3)


@pytest.mark.parametrize("router_out,path", [
    ('{"status": "call", "tool": "search_direct_flight", "arguments": {}}', "draft"),
    ('{"status": "call", "tool": "search_direct_flights", "arguments": {}}', "fuzzy"),
    ('{"status": "call", "tool": "lookup_planes", "arguments": {"origin": "ORD"}}', "bm25_unknown"),
    ('{"status": "none", "tool": null, "arguments": null, "reason": "r", "task": "search direct flights"}', "bm25_abstain"),
    ("not json", "bm25_unparsed"),
])
def test_lazy_candidates(gen, cat, router_out, path):
    c = case(gen, "air_search", "near_miss")
    arm = LazyLoaded(client=None, catalog=cat, k=2, abstention_top_m=3)
    names, got = arm.candidates(c, parse_output(router_out))
    assert got == path
    assert len(names) == (3 if path in ("draft", "fuzzy", "bm25_unknown", "bm25_unparsed", "bm25_abstain") else 0)
    assert all(n in c.tools for n in names)
    if path == "bm25_abstain":
        assert "search_direct_flight" in names


# ----------------------------------------------------------------------------- chat mapping

def test_to_chat_alternates_and_folds_tool_results():
    msgs = [Message(role="user", content="a"), Message(role="assistant", content="{}"),
            Message(role="tool", tool_name="ls", content="[]"), Message(role="user", content="b")]
    chat = to_chat("sys", msgs)
    assert [m["role"] for m in chat] == ["system", "user", "assistant", "user"]
    assert chat[-1]["content"].startswith("TOOL_RESULT (ls): []") and chat[-1]["content"].endswith("b")


# ----------------------------------------------------------------------------- mock end-to-end

def fake_server(cases):
    """Scripted llama-server: router/monolithic pick the trap on near-miss cases and abstain on single
    cases; the validator always answers with the gold (wrapped in a fence to exercise lenient parsing)."""
    by_request = {c.latest_user_turn: c for c in cases}

    def gold_json(c):
        if c.gold.status == "none":
            return {"status": "reject", "tool": None, "arguments": None, "reason": "no tool"}
        return {"status": "call", "tool": c.gold.tool, "arguments": resolve_example(c.gold.arguments)}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        system, user = body["messages"][0]["content"], body["messages"][-1]["content"]
        if "stateless tool-call validation" in system:
            req = user.split("USER_REQUEST:\n", 1)[1].split("\n\nDRAFT_CALL:", 1)[0]
            text = "```json\n" + json.dumps(gold_json(by_request[req])) + "\n```"
        else:
            req = user.split("\n")[-1]
            c = by_request[req]
            if c.task_type == "near_miss":
                text = json.dumps({"status": "call", "tool": c.meta["trap"], "arguments": {}})
            elif c.task_type == "single":
                text = json.dumps({"status": "none", "tool": None, "arguments": None, "reason": "unsure",
                                   "task": req})
            else:
                text = json.dumps(gold_json(c))
        usage = {"prompt_tokens": 100, "completion_tokens": 20}
        timings = {"prompt_n": 60, "cache_n": 40, "prompt_ms": 12.5, "predicted_n": 20, "predicted_ms": 30.0}
        return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                                         "usage": usage, "timings": timings})
    return httpx.MockTransport(handler)


def test_end_to_end_mock(gen, cat, tmp_path):
    cases = [case(gen, a["id"], task, n=10, density="high", t=t)
             for a in gen.anchors[:4] for task in ("single", "near_miss", "arg_repair", "abstention") for t in (1, 5)]
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text("".join(c.model_dump_json() + "\n" for c in cases))
    client = LlamaClient(transport=fake_server(cases))
    arms = [Monolithic(client, cat), StatelessFull(client, cat), LazyLoaded(client, cat, k=2)]
    Runner(arms, tmp_path / "raw" / "fake", model="fake", quant="Q4_K_M", seed=0, fp="x").run(cases)
    Runner(arms, tmp_path / "raw" / "fake", model="fake", quant="Q4_K_M", seed=0, fp="x").run(cases)  # resume
    df = score(tmp_path / "raw", cases_path, cat)
    assert len(df) == 3 * len(cases)  # resume added nothing
    s = aggregate(df, ["arm", "task_type"]).set_index(["arm", "task_type"])
    # Monolithic follows the scripted router behaviour: trap on near-miss, abstains on single.
    assert s.loc[("A", "near_miss"), "wrong_tool"] == 1.0
    assert s.loc[("A", "single"), "false_negative_call"] == 1.0
    # Arm B validator sees all schemas and always answers with gold.
    assert s.loc[("B", "near_miss"), "exact_match"] == 1.0
    assert s.loc[("B", "near_miss"), "cross_tool_recovery_rate"] == 1.0
    assert s.loc[("B", "single"), "abstention_recovery_rate"] == 1.0
    assert s.loc[("B", "single"), "skip_mode_exact_match"] == 0.0  # skipping the validator loses these
    assert s.loc[("B", "abstention"), "induced_false_positive_rate"] == 0.0
    # Lenient parse was used for the fenced validator output.
    assert (df[df.arm == "B"]["parse_mode"] == "lenient").all()
    assert (df["cached_tokens"] > 0).all()


def test_llama_log_buffers_parses_real_allocation_only():
    from slmtools.telemetry.gpu import llama_log_buffers
    b = llama_log_buffers(ROOT / "tests" / "fixture_llama_lv4.log")
    assert b["model"] > 700 and b["kv"] > 0 and b["compute"] > 0
    assert abs(b["model"] + b["kv"] + b["compute"] - b["projected_total"]) < 5  # matches llama.cpp's projection


def test_same_membership_same_toolbox_id(gen):
    a = next(x for x in gen.anchors if x["id"] == "ticket_create")
    single = gen.build_case(a, "single", 25, "high", 1)
    near = gen.build_case(a, "near_miss", 25, "high", 1)
    if set(single.tools) == set(near.tools):
        assert single.toolbox_id == near.toolbox_id


def _synthetic(p_by_arm, anchors=30, reps=4, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    rows = []
    for anchor in range(anchors):
        for n in (10, 25, 50):
            for arm, p in p_by_arm.items():
                for rep in range(reps):
                    rows.append({"model": "m", "task_type": "single", "arm": arm, "n": n, "anchor": anchor,
                                 "case_id": f"{anchor}-{n}-{rep}", "exact_match": bool(rng.random() < p(n))})
    return pd.DataFrame(rows)


def test_crossover_recovers_known_threshold():
    from slmtools.analysis.stats import crossover_n
    # A degrades with N, B is flat at 0.6: A = 0.6 at N = 25, so B overtakes A there.
    df = _synthetic({"A": lambda n: 0.9 - 0.012 * n, "B": lambda n: 0.6})
    out = crossover_n(df, split_arm="B", n_boot=200)
    row = out.iloc[0]
    assert row["direction"] == "split gains with N" and row["overtakes_in_range"]
    assert 15 < row["n_star"] < 40
    assert row["d_slope_ci_low"] > 0
    assert row["p_overtake_in_range"] > 0.5


def test_crossover_reports_falling_behind_without_n_star():
    from slmtools.analysis.stats import crossover_n
    # B starts level with A and degrades: it never overtakes, so no N* is reported.
    df = _synthetic({"A": lambda n: 0.8, "B": lambda n: 0.85 - 0.01 * n})
    row = crossover_n(df, split_arm="B", n_boot=200).iloc[0]
    assert row["direction"] == "split loses with N"
    assert not row["overtakes_in_range"] and pd.isna(row["n_star"])


def test_paired_clustered_detects_difference_and_null():
    from slmtools.analysis.stats import paired_clustered
    df = _synthetic({"A": lambda n: 0.9, "B": lambda n: 0.6, "C_k2": lambda n: 0.9})
    out = paired_clustered(df, n_boot=500, n_perm=2000).set_index("arm")
    assert out.loc["B", "diff"] < -0.2 and out.loc["B", "ci_high"] < 0 and out.loc["B", "p_value"] < 0.01
    assert out.loc["C_k2", "ci_low"] < 0 < out.loc["C_k2", "ci_high"] and out.loc["C_k2", "p_value"] > 0.05


def test_paired_clustered_pools_models_without_collapsing_cases():
    from slmtools.analysis.stats import paired_clustered
    m1 = _synthetic({"A": lambda n: 1.0, "B": lambda n: 1.0})
    m2 = _synthetic({"A": lambda n: 1.0, "B": lambda n: 0.0}).assign(model="m2")
    out = paired_clustered(pd.concat([m1, m2]), by=("task_type",), n_boot=200, n_perm=200).iloc[0]
    assert out["n_pairs"] == len(m1) // 2 * 2 and abs(out["diff"] + 0.5) < 1e-9


def test_arg_repair_breakdown_decomposes_router_outcomes():
    from slmtools.analysis.breakdowns import arg_repair_breakdown
    rows = [  # (router_exact, final exact)
        (True, False), (False, False), (False, True), (True, True)]
    df = pd.DataFrame([{"model": "m", "arm": "B", "task_type": "arg_repair", "history_dependent": False, "t": 1,
                        "router_exact": r, "exact_match": f} for r, f in rows])
    out = arg_repair_breakdown(df).iloc[0]
    assert out["override"] == 0.25 and out["failed_repair"] == 0.25 and out["repaired"] == 0.25
    assert out["t_group"] == "T=1" and not out["hd_active"]


def test_position_breakdown_detects_middle_dip():
    import numpy as np
    from slmtools.analysis.breakdowns import position_breakdown
    rng = np.random.default_rng(1)
    rows = []
    for anchor in range(40):
        for rep in range(12):
            pos = rng.random()
            p = 0.5 if 1 / 3 <= pos <= 2 / 3 else 0.9
            rows.append({"arm": "A", "n": 50, "anchor": anchor, "anchor_pos": pos,
                         "exact_match": bool(rng.random() < p)})
    out = position_breakdown(pd.DataFrame(rows), n_boot=500).iloc[0]
    assert out["middle_minus_outer"] < -0.25 and out["ci_high"] < 0


# ----------------------------------------------------------------------------- diagnostic arms

def recording_server(reply, complete=lambda body: ""):
    """Mock llama-server that records every request (path, body). Chat requests are answered with
    reply(body), raw /completion requests with complete(body); /apply-template renders a fake template."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((request.url.path, body))
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "<T>" + body["messages"][-1]["content"] + "<GEN>"})
        if request.url.path == "/completion":
            return httpx.Response(200, json={"content": complete(body), "timings": {"prompt_n": 3, "predicted_n": 2}})
        return httpx.Response(200, json={"choices": [{"message": {"content": reply(body)}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "timings": {}})
    return httpx.MockTransport(handler), seen


LAZY = {"abstention_top_m": 3, "unknown_tool_fuzzy_cutoff": 80}
REJECT = json.dumps({"status": "reject", "tool": None, "arguments": None, "reason": "x"})


def test_oracle_router_forces_decision_on_raw_prompt(gen, cat):
    from slmtools.arms.base import make_arm
    a = gen.anchors[0]
    call_case = case(gen, a["id"], "near_miss", n=10, density="high", t=5)
    none_case = case(gen, a["id"], "abstention", n=10, density="high", t=1)

    def cont(body):  # router continuation of the prefilled reply
        if body["prompt"].endswith('"arguments":'):
            return ' {"x": 1}}'
        return 'Only baggage counts can be updated.", "task": "File a lost bag claim"}'
    transport, seen = recording_server(lambda b: REJECT, cont)
    client = LlamaClient(transport=transport)
    for spec in ({"id": "B_oracle", "kind": "stateless_full", "oracle_router": True},
                 {"id": "C_oracle", "kind": "lazy", "k": 2, "oracle_router": True}):
        arm = make_arm(spec, client, cat, LAZY)
        seen.clear()
        r = arm.run(call_case)
        paths = [p for p, _ in seen]
        assert paths == ["/apply-template", "/completion", "/v1/chat/completions"]
        # The template is applied to the normal router messages (no assistant turn), and the prefix is
        # appended directly after the rendered generation prompt.
        assert seen[0][1]["messages"][-1]["role"] == "user"
        assert seen[1][1]["prompt"].endswith('<GEN>{"status": "call", "tool": "%s", "arguments":' % call_case.gold.tool)
        assert seen[1][1]["id_slot"] == 0 and "messages" not in seen[1][1]
        assert r.router_call == {"status": "call", "tool": call_case.gold.tool, "arguments": {"x": 1}}
        assert r.router_forced is False and len(r.calls) == 2
        if spec["kind"] == "lazy":
            assert r.candidates[0] == call_case.gold.tool and r.lookup_path == "draft"
        seen.clear()
        r = arm.run(none_case)
        assert seen[1][1]["prompt"].endswith('<GEN>{"status": "none", "tool": null, "arguments": null, "reason": "')
        # The router wrote its own reason and task; nothing was substituted.
        assert r.router_call == {"status": "none", "reason": "Only baggage counts can be updated.",
                                 "task": "File a lost bag claim"}
        assert r.router_forced is False and len(r.calls) == 2


def test_oracle_router_passes_unparseable_continuation_raw(gen, cat):
    from slmtools.arms.base import make_arm
    a = gen.anchors[0]
    transport, _ = recording_server(lambda b: "{}", lambda b: "oops")
    arm = make_arm({"id": "B_oracle", "kind": "stateless_full", "oracle_router": True},
                   LlamaClient(transport=transport), cat, {})
    c = case(gen, a["id"], "single", n=10, density="low", t=1)
    r = arm.run(c)
    # Unparseable continuation: passed to the validator raw, as in the normal pipeline.
    assert r.router_forced is True and r.router_call is None and r.router_raw.endswith("oops")
    assert r.router_raw.startswith('{"status": "call", "tool": "%s"' % c.gold.tool)
    n = case(gen, a["id"], "abstention", n=10, density="low", t=1)
    r = arm.run(n)
    assert r.router_forced is True and r.router_raw.startswith('{"status": "none"')


def test_hist_validator_sees_history_after_cached_schemas(gen, cat):
    from slmtools.arms.base import make_arm
    c = case(gen, gen.anchors[0]["id"], "arg_repair", n=10, density="high", t=5)
    transport, seen = recording_server(lambda b: json.dumps({"status": "call", "tool": c.gold.tool, "arguments": {}}))
    client = LlamaClient(transport=transport)
    b = make_arm({"id": "B", "kind": "stateless_full"}, client, cat, {})
    h = make_arm({"id": "B_hist", "kind": "stateless_full", "validator_history": True}, client, cat, {})
    b.run(c)
    h.run(c)
    vb, vh = seen[1][1]["messages"], seen[3][1]["messages"]
    assert len(vb) == 2 and len(vh) == len(to_chat("s", c.messages))
    assert vh[0]["content"].startswith("You are a tool-call validation and repair agent.")
    # Same schema block in both system prompts -> the prefix up to the rules is shared and cacheable.
    assert vh[0]["content"].split("Rules:")[0].split("\n", 1)[1] == vb[0]["content"].split("Rules:")[0].split("\n", 1)[1]
    assert vh[-1]["content"].endswith(vb[-1]["content"]) and "DRAFT_CALL:" in vh[-1]["content"]
    assert vh[1:-1] == to_chat("s", c.messages)[1:-1]


def test_c_hist_validator_sees_history_with_same_candidates(gen, cat):
    from slmtools.arms.base import make_arm
    c = case(gen, gen.anchors[0]["id"], "arg_repair", n=10, density="high", t=5)
    transport, seen = recording_server(lambda b: json.dumps({"status": "call", "tool": c.gold.tool, "arguments": {}}))
    client = LlamaClient(transport=transport)
    lazy = {"abstention_top_m": 3, "unknown_tool_fuzzy_cutoff": 80}
    cc = make_arm({"id": "C_k2", "kind": "lazy", "k": 2}, client, cat, lazy)
    ch = make_arm({"id": "C_hist", "kind": "lazy", "k": 2, "validator_history": True}, client, cat, lazy)
    rc, rh = cc.run(c), ch.run(c)
    assert rh.candidates == rc.candidates and rh.lookup_path == rc.lookup_path
    vc, vh = seen[1][1]["messages"], seen[3][1]["messages"]
    assert len(vc) == 2 and len(vh) == len(to_chat("s", c.messages))
    assert vh[0]["content"].startswith("You are a tool-call validation and repair agent.")
    assert vh[0]["content"].split("Rules:")[0].split("\n", 1)[1] == vc[0]["content"].split("Rules:")[0].split("\n", 1)[1]
    assert vh[-1]["content"].endswith(vc[-1]["content"]) and vh[1:-1] == to_chat("s", c.messages)[1:-1]


def test_validator_history_rejected_for_monolithic(cat):
    from slmtools.arms.base import make_arm
    with pytest.raises(ValueError):
        make_arm({"id": "A_hist", "kind": "monolithic", "validator_history": True}, LlamaClient(transport=None), cat, {})


def test_chat_records_reasoning_trace_length():
    """Thinking must be off; if a server still splits off a reasoning trace, its length is logged per call."""
    import httpx
    from slmtools.backend.llamacpp import LlamaClient

    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}", "reasoning_content": "abc"},
                                                      "finish_reason": "stop"}], "usage": {}})
    client = LlamaClient(transport=httpx.MockTransport(handler))
    out = client.chat([{"role": "user", "content": "hi"}], slot=0, role="agent")
    assert out.stats.reasoning_chars == 3 and out.text == "{}"
