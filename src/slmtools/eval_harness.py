"""Score episodes and aggregate the paper's metrics.

Per-episode outcome (exactly one label):
  correct | invalid_json | wrong_tool | schema_error | arg_value_mismatch | false_positive_call | false_negative_call
Precedence: invalid_json, then abstention errors, then wrong_tool, then schema_error, then arg_value_mismatch.
`reject` and `none` both count as abstention.

Router->validator deltas (Arms B and C), each computed from the router's own output scored with the
same rules:
  cross_tool_recovery_rate     router picked a wrong (existing or hallucinated) tool -> final has the right tool
  repair_rate                  router had the right tool but bad args/schema -> final is correct
  harmful_override_rate        router was correct -> final is not
  abstention_recovery_rate     router abstained, gold is a call -> final is correct
  induced_false_positive_rate  router abstained, gold is none -> final calls a tool
Skip mode (post hoc): the outcome if the validator were skipped whenever the router abstains.

Usage: uv run python -m slmtools.eval_harness results/raw --cases data/cases/cases_v1.jsonl --out results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from jsonschema import Draft202012Validator

from slmtools.catalog.build import Catalog
from slmtools.matching import args_mismatches
from slmtools.runner import load_cases
from slmtools.types import Case, ToolCall

ROOT = Path(__file__).resolve().parents[2]
ABSTAIN = ("none", "reject")


def schema_valid(catalog: Catalog, case: Case, tool: str, args: dict[str, Any]) -> bool:
    if tool not in case.tools:
        return False
    return Draft202012Validator(catalog[tool].parameters).is_valid(args)


def outcome(call: dict[str, Any] | None, case: Case, catalog: Catalog) -> dict[str, Any]:
    """Score one contract object against the case's gold."""
    gold_calls = [case.gold] + list(case.alt_gold)
    if call is None:
        return {"label": "invalid_json", "tool_ok": False, "is_call": False, "schema_ok": None}
    pred = ToolCall.model_validate(call)
    if pred.status in ABSTAIN:
        label = "correct" if case.gold.status == "none" else "false_negative_call"
        return {"label": label, "tool_ok": case.gold.status == "none", "is_call": False, "schema_ok": None}
    args = pred.arguments or {}
    s_ok = schema_valid(catalog, case, pred.tool, args)
    if case.gold.status == "none":
        return {"label": "false_positive_call", "tool_ok": False, "is_call": True, "schema_ok": s_ok}
    matching_tool = [g for g in gold_calls if g.tool == pred.tool]
    if not matching_tool:
        return {"label": "wrong_tool", "tool_ok": False, "is_call": True, "schema_ok": s_ok}
    if not s_ok:
        return {"label": "schema_error", "tool_ok": True, "is_call": True, "schema_ok": False}
    schema = catalog[pred.tool].parameters
    if any(not args_mismatches(args, g.arguments or {}, schema) for g in matching_tool):
        return {"label": "correct", "tool_ok": True, "is_call": True, "schema_ok": True}
    return {"label": "arg_value_mismatch", "tool_ok": True, "is_call": True, "schema_ok": True}


def anchor_position(case: Case) -> float | None:
    tool = case.gold.tool if case.gold.status == "call" else case.meta.get("lure")
    if tool not in case.tools or len(case.tools) < 2:
        return None
    return case.tools.index(tool) / (len(case.tools) - 1)


def score_row(row: dict[str, Any], case: Case, catalog: Catalog) -> dict[str, Any]:
    final = outcome(row.get("final_call"), case, catalog)
    out = {
        "key": row["key"], "model": row["model"], "quant": row["quant"], "arm": row["arm"], "case_id": case.id,
        "anchor": case.anchor, "task_type": case.task_type, "n": case.n, "density": case.density, "t": case.t,
        "toolbox_id": case.toolbox_id, "gold_call": case.gold.status == "call",
        "history_dependent": bool(case.meta.get("history_dependent")),
        "repairs": ",".join(case.meta.get("repairs", [])),
        "label": final["label"], "exact_match": final["label"] == "correct", "tool_ok": final["tool_ok"],
        "is_call": final["is_call"], "schema_ok": final["schema_ok"],
        "parse_mode": row.get("final_parse_mode"), "error": row.get("error"),
        "latency_ms": row.get("latency_ms", 0.0), "lookup_path": row.get("lookup_path"),
        "router_forced": row.get("router_forced"),
        "gold_in_candidates": (case.gold.tool in row["candidates"]) if row.get("candidates") is not None
        and case.gold.status == "call" else None,
        # Abstention cases: the anchor tool is the lure. Did retrieval put it in front of the validator,
        # and did the final answer call it?
        "lure_in_candidates": (case.meta["lure"] in row["candidates"]) if row.get("candidates") is not None
        and case.meta.get("lure") else None,
        "called_lure": bool(case.meta.get("lure")) and (row.get("final_call") or {}).get("tool") == case.meta["lure"],
        # Relative position (0 = first, 1 = last) of the anchor tool (gold tool, or the lure in abstention
        # cases) in the order the tools are shown to the model. The order is a seeded shuffle, so this is a
        # randomized position for the lost-in-the-middle check.
        "anchor_pos": anchor_position(case),
    }
    calls = row.get("calls", [])
    out["prompt_tokens"] = sum(c.get("prompt_tokens", 0) for c in calls)
    out["completion_tokens"] = sum(c.get("completion_tokens", 0) for c in calls)
    out["cached_tokens"] = sum(c.get("cached_tokens", 0) for c in calls)
    for c in calls:
        out[f"{c['role']}_prompt_tokens"] = c.get("prompt_tokens", 0)
        out[f"{c['role']}_cached_tokens"] = c.get("cached_tokens", 0)
        out[f"{c['role']}_ttft_ms"] = c.get("prompt_ms", 0.0)
    if row.get("router_parse_mode") is not None:  # Arms B / C
        router = outcome(row.get("router_call"), case, catalog)
        rcall = row.get("router_call") or {}
        router_abstained = rcall.get("status") in ABSTAIN
        out.update({
            "router_label": router["label"], "router_exact": router["label"] == "correct",
            "router_abstained": router_abstained,
            # Skip mode: router abstention is final; otherwise the validator's output is final.
            "skip_label": router["label"] if router_abstained else final["label"],
        })
        out["skip_exact"] = out["skip_label"] == "correct"
    return out


def model_tiers() -> dict[str, str]:
    import yaml
    cfg = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())
    return {m["id"]: tier for tier, ms in cfg["tiers"].items() for m in ms}


def score(raw_dir: Path, cases_path: Path, catalog: Catalog) -> pd.DataFrame:
    cases = {c.id: c for c in load_cases(cases_path)}
    rows = []
    for path in sorted(raw_dir.rglob("*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append(score_row(r, cases[r["case_id"]], catalog))
    df = pd.DataFrame(rows)
    if len(df):
        df["tier"] = df["model"].map(model_tiers())
    return df


def _rate(mask_num: pd.Series, mask_den: pd.Series) -> float:
    den = int(mask_den.sum())
    return float((mask_num & mask_den).sum() / den) if den else float("nan")


def aggregate(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    def summarize(g: pd.DataFrame) -> dict[str, Any]:
        calls = g["is_call"].astype(bool)
        s = {
            "episodes": len(g),
            "exact_match": g["exact_match"].mean(),
            "tool_selection_acc": g["tool_ok"].mean(),
            "schema_compliance": g.loc[calls, "schema_ok"].astype(bool).mean() if calls.any() else float("nan"),
            "strict_json_rate": (g["parse_mode"] == "strict").mean(),
            "latency_p50_ms": g["latency_ms"].quantile(0.5), "latency_p95_ms": g["latency_ms"].quantile(0.95),
            "prompt_tokens_mean": g["prompt_tokens"].mean(), "completion_tokens_mean": g["completion_tokens"].mean(),
        }
        for label in ("invalid_json", "wrong_tool", "schema_error", "arg_value_mismatch",
                      "false_positive_call", "false_negative_call"):
            s[label] = (g["label"] == label).mean()
        if "router_label" in g and g["router_label"].notna().any():
            rl, fl = g["router_label"], g["label"]
            gold_call = g["gold_call"].astype(bool)
            rabst = g["router_abstained"].fillna(False).astype(bool)
            s.update({
                "router_exact_match": g["router_exact"].mean(),
                "cross_tool_recovery_rate": _rate(g["tool_ok"].astype(bool), (rl == "wrong_tool")),
                "repair_rate": _rate(fl == "correct", rl.isin(["schema_error", "arg_value_mismatch"])),
                "harmful_override_rate": _rate(fl != "correct", rl == "correct"),
                "abstention_recovery_rate": _rate(fl == "correct", rabst & gold_call),
                "induced_false_positive_rate": _rate(g["is_call"].astype(bool), rabst & ~gold_call),
                "skip_mode_exact_match": g["skip_exact"].mean(),
            })
        return s

    # Groups differ in keys (router metrics exist only for B/C), so build rows explicitly.
    rows = []
    for keys, g in df.groupby(by, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rows.append(dict(zip(by, keys)) | summarize(g))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog" / "catalog.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    df = score(args.raw_dir, args.cases, Catalog.load(args.catalog))
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "scored_episodes.csv", index=False)
    summary = aggregate(df, ["model", "arm"])
    summary.to_csv(args.out / "summary_by_model_arm.csv", index=False)
    aggregate(df, ["model", "arm", "task_type", "n", "density", "t"]).to_csv(args.out / "summary_by_cell.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
