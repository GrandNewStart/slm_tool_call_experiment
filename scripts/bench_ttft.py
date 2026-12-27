"""RQ3 micro-benchmark: cold vs warm prefix-cache TTFT and latency per arm.

For a sample of toolboxes per (N, density), each arm runs:
  cold   - both slots erased first (nothing cached)
  warm   - the same episode again (the static system prefix and history are cached)
  steady - a *different* case with the same toolbox right after (prefix cached, new request);
           this is what a deployed agent with a fixed toolbox sees most of the time.
Server-side `prompt_ms` is the TTFT proxy (excludes network); `wall_ms` is client-observed.
Requires a server started with --cache-ram 0 and --slot-save-path (LlamaServer does both).

Usage: uv run python scripts/bench_ttft.py --url http://127.0.0.1:8080 --model qwen-4b --per-cell 5
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
import yaml

from slmtools.arms.base import make_arm
from slmtools.backend.llamacpp import ROUTER_SLOT, VALIDATOR_SLOT, LlamaClient
from slmtools.catalog.build import Catalog
from slmtools.runner import load_cases

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cases", type=Path, default=ROOT / "data" / "cases" / "cases_v1.jsonl")
    ap.add_argument("--per-cell", type=int, default=5, help="toolboxes sampled per (N, density, T)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "bench")
    args = ap.parse_args()

    matrix = yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text())
    cat = Catalog.load(ROOT / "data" / "catalog" / "catalog.jsonl")
    client = LlamaClient(args.url, decoding={"temperature": 0.0, "top_k": 1, "max_tokens": 256, "seed": matrix["seed"]})
    arms = [make_arm(a, client, cat, matrix["lazy"]) for a in matrix["arms"]]

    by_box: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for c in load_cases(args.cases):
        by_box[(c.n, c.density, c.t)][c.toolbox_id].append(c)
    rng = random.Random(matrix["seed"])
    rows = []
    for (n, density, t), boxes in sorted(by_box.items()):
        eligible = [b for b, cs in boxes.items() if len(cs) >= 2]
        for box in rng.sample(sorted(eligible), min(args.per_cell, len(eligible))):
            first, second = boxes[box][0], boxes[box][1]
            for arm in arms:
                client.erase_slot(ROUTER_SLOT)
                client.erase_slot(VALIDATOR_SLOT)
                for condition, case in (("cold", first), ("warm", first), ("steady", second)):
                    r = arm.run(case)
                    for call in r.calls:
                        rows.append({"model": args.model, "arm": arm.id, "n": n, "density": density, "t": t,
                                     "toolbox_id": box, "condition": condition, "episode_ms": r.latency_ms, **call})
    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / f"ttft_{args.model}.csv", index=False)
    print(df.groupby(["arm", "role", "condition"])[["prompt_ms", "cached_tokens", "prompt_tokens"]].median().round(1))


if __name__ == "__main__":
    main()
