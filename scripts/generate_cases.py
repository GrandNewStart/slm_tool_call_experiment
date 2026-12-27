"""Generate and validate the case matrix -> data/cases/cases_v<version>.jsonl (+ manifest with sha256).

Usage: uv run python scripts/generate_cases.py [--version 1] [--audit-sample 0.1]
Dev set: uv run python scripts/generate_cases.py --version dev2 --anchors anchors_dev.yaml --rotate-t
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import yaml

from slmtools.catalog.build import Catalog
from slmtools.dataset.generate import Generator
from slmtools.dataset.validate import check_case, check_specs

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="1")
    ap.add_argument("--audit-sample", type=float, default=0.10, help="fraction written to the hand-audit sheet")
    ap.add_argument("--anchors", default="anchors.yaml", help="anchor spec file in data/specs/")
    ap.add_argument("--rotate-t", action="store_true", help="one conversation length per anchor instead of all")
    args = ap.parse_args()

    matrix = yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text())
    cat = Catalog.load(ROOT / "data" / "catalog" / "catalog.jsonl")
    gen = Generator.from_files(cat, ROOT / "data" / "specs", matrix["seed"], args.anchors)

    problems = check_specs(gen)
    if problems:
        raise SystemExit("spec problems:\n  " + "\n  ".join(problems))

    cases = gen.generate(matrix["tool_counts"], matrix["densities"], matrix["conversation_lengths"],
                         matrix["task_types"], rotate_t=args.rotate_t)
    problems = [p for c in cases for p in check_case(c, cat)]
    if len({c.id for c in cases}) != len(cases):
        problems.append("duplicate case ids")
    if problems:
        raise SystemExit(f"{len(problems)} case problems:\n  " + "\n  ".join(problems[:50]))

    out_dir = ROOT / "data" / "cases"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"cases_v{args.version}.jsonl"
    body = "".join(c.model_dump_json() + "\n" for c in cases)
    path.write_text(body)
    digest = hashlib.sha256(body.encode()).hexdigest()

    rng = random.Random(matrix["seed"])
    # Audit sample: T=1 cases of each anchor/task (the request wording is shared across cells).
    base = [c for c in cases if (args.rotate_t or c.t == 1) and c.n == min(matrix["tool_counts"])
            and c.density == "high"]
    audit = rng.sample(base, max(1, round(len(base) * args.audit_sample)))
    with (out_dir / f"audit_v{args.version}.csv").open("w") as f:
        f.write("case_id,task_type,request,gold,trap,verdict(ok/fix),note\n")
        for c in audit:
            gold = json.dumps(c.gold.model_dump(exclude_none=True)).replace('"', '""')
            req = c.latest_user_turn.replace('"', '""')
            f.write(f'{c.id},{c.task_type},"{req}","{gold}",{c.meta.get("trap", "")},,\n')

    manifest = {
        "version": args.version, "sha256": digest, "n_cases": len(cases),
        "by_task": Counter(c.task_type for c in cases), "anchors": len(gen.anchors),
        "unique_toolboxes": len({c.toolbox_id for c in cases}),
        "seed": matrix["seed"], "anchors_file": args.anchors, "rotate_t": args.rotate_t,
    }
    (out_dir / f"manifest_v{args.version}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
