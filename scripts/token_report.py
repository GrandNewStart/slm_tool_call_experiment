"""Token cost of the schema contexts per toolbox, with the model's own tokenizer (via /tokenize).

Reports, per (N, density): tokens of the full-JSON block vs the coarse block, the reduction ratio
(CONTEXT.md expects 70-85%), and the full system-prompt sizes of each arm.

Usage: uv run python scripts/token_report.py --url http://127.0.0.1:8080 --model qwen-4b
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from slmtools import prompts
from slmtools.backend.llamacpp import LlamaClient
from slmtools.catalog.build import Catalog
from slmtools.catalog.coarse import coarse_block, full_json_block
from slmtools.runner import load_cases

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cases", type=Path, default=ROOT / "data" / "cases" / "cases_v1.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "tokens")
    args = ap.parse_args()
    client = LlamaClient(args.url)
    cat = Catalog.load(ROOT / "data" / "catalog" / "catalog.jsonl")
    seen, rows = set(), []
    for c in load_cases(args.cases):
        if c.toolbox_id in seen:
            continue
        seen.add(c.toolbox_id)
        tools = [cat[n] for n in c.tools]
        full, coarse = full_json_block(tools), coarse_block(tools)
        rows.append({
            "model": args.model, "toolbox_id": c.toolbox_id, "n": c.n, "density": c.density,
            "full_tokens": client.tokenize(full), "coarse_tokens": client.tokenize(coarse),
            "arm_a_system": client.tokenize(prompts.arm_a_system(full)),
            "router_system": client.tokenize(prompts.router_system(coarse)),
            "validator_b_system": client.tokenize(prompts.validator_b_system(full)),
        })
    df = pd.DataFrame(rows)
    df["reduction"] = 1 - df["coarse_tokens"] / df["full_tokens"]
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / f"tokens_{args.model}.csv", index=False)
    print(df.groupby(["n", "density"])[["full_tokens", "coarse_tokens", "reduction"]].agg(["mean", "max"]).round(3))


if __name__ == "__main__":
    main()
