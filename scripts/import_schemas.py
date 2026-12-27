"""Build data/catalog/pool.jsonl (all normalized candidate tools) from data/raw/.

Usage: uv run python scripts/import_schemas.py
"""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from pathlib import Path

from slmtools.catalog.importers import (
    dedupe_names, github_documented_tools, load_bfcl_singletons, load_bfcl_multi_turn, load_github_mcp, load_tau,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "catalog"


def commit(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def main() -> None:
    bfcl_dir = RAW / "bfcl_src" / "berkeley-function-call-leaderboard" / "bfcl_eval" / "data"
    tools = (
        load_bfcl_multi_turn(bfcl_dir, commit(RAW / "bfcl_src"))
        + load_tau(RAW / "tau_src", commit(RAW / "tau_src"))
        + load_github_mcp(RAW / "ghmcp_src" / "pkg" / "github" / "__toolsnaps__", commit(RAW / "ghmcp_src"),
                          documented=github_documented_tools(RAW / "ghmcp_src" / "README.md"))
        + load_bfcl_singletons(bfcl_dir, commit(RAW / "bfcl_src"))
    )
    tools, renames = dedupe_names(tools)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "pool.jsonl").open("w") as f:
        for t in tools:
            f.write(t.model_dump_json() + "\n")
    (OUT / "renames.json").write_text(json.dumps(renames, indent=2) + "\n")
    fams = Counter(t.family for t in tools if not t.family.startswith("single:"))
    print(f"{len(tools)} tools, {len(renames)} renames")
    for fam, n in sorted(fams.items()):
        print(f"  {fam:28s} {n}")
    print(f"  singleton candidates        {sum(t.family.startswith('single:') for t in tools)}")


if __name__ == "__main__":
    main()
