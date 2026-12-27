"""Import real-world tool schemas and normalize them to one JSON-Schema dialect.

Sources (cloned into data/raw/ by scripts/fetch_sources.sh, never executed):
- BFCL v4 multi-turn API classes and `live_simple` functions (Apache-2.0)
- tau-bench airline/retail tools (MIT): schemas read from `get_info()` via `ast`, not imported
- GitHub MCP server tool snapshots `__toolsnaps__/*.snap` (MIT)
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

from slmtools.types import ToolSchema

BFCL_TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "list": "array", "int": "integer",
                 "str": "string", "bool": "boolean"}
DROP_KEYS = {"x-mcp-header", "response", "$schema", "additionalProperties", "title"}
_BFCL_PREFIX = re.compile(r"^This tool belongs to .*?Tool description:\s*", re.S)


def normalize_schema(node: Any) -> Any:
    """Recursively map BFCL type names to JSON Schema and drop non-semantic keys."""
    if isinstance(node, list):
        return [normalize_schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in DROP_KEYS:
            continue
        if key == "type" and isinstance(value, str):
            if value == "any":
                continue
            value = BFCL_TYPE_MAP.get(value, value)
        if key == "properties" and isinstance(value, dict):
            out[key] = {k: normalize_schema(v) for k, v in value.items()}
            continue
        out[key] = normalize_schema(value)
    return out


_ENUM_IN_DESC = re.compile(r"\[Enum\]:\s*(\[[^\]]*\]|[^.\n]+)")


def lift_description_enums(node: Any) -> Any:
    """BFCL encodes enums as '[Enum]: [..]' in descriptions; lift them into a real `enum` keyword."""
    if isinstance(node, list):
        return [lift_description_enums(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {k: lift_description_enums(v) for k, v in node.items()}
    desc = out.get("description")
    target = None
    if out.get("type") == "string" and "enum" not in out:
        target = out
    elif out.get("type") == "array" and isinstance(out.get("items"), dict) and out["items"].get("type") == "string" \
            and "enum" not in out["items"]:
        target = out["items"] = dict(out["items"])
    if isinstance(desc, str) and target is not None:
        m = _ENUM_IN_DESC.search(desc)
        if m:
            raw = m.group(1).strip()
            try:
                values = json.loads(raw) if raw.startswith("[") else [v.strip() for v in raw.split(",")]
            except json.JSONDecodeError:
                values = None
            if values and all(isinstance(v, str) and v for v in values):
                target["enum"] = values
    return out


def _params(schema: dict[str, Any]) -> dict[str, Any]:
    p = lift_description_enums(normalize_schema(schema or {"type": "object", "properties": {}}))
    p.setdefault("type", "object")
    p.setdefault("properties", {})
    if "required" in p:
        p["required"] = [r for r in p["required"] if r in p["properties"]]
    return p


def _clean_desc(text: str) -> str:
    return re.sub(r"\s+", " ", _BFCL_PREFIX.sub("", text or "")).strip()


# --------------------------------------------------------------------------- BFCL

def load_bfcl_multi_turn(data_dir: Path, commit: str) -> list[ToolSchema]:
    tools = []
    skip = {"memory_kv", "memory_rec_sum", "memory_vector", "web_search"}  # v4 agentic, not API families
    for path in sorted((data_dir / "multi_turn_func_doc").glob("*.json")):
        api = path.stem
        if api in skip:
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            f = json.loads(line)
            tools.append(ToolSchema(
                name=f["name"], description=_clean_desc(f["description"]), parameters=_params(f.get("parameters")),
                family=f"bfcl:{api}", source=f"bfcl-v4:multi_turn/{api}@{commit[:7]}",
            ))
    return tools


def load_bfcl_singletons(data_dir: Path, commit: str, files: tuple[str, ...] = (
        "BFCL_v4_live_simple.json", "BFCL_v4_simple_python.json")) -> list[ToolSchema]:
    """One-off functions used as distinct-domain (low-density) distractors. Dots in names become '_'."""
    tools, seen = [], set()
    for fname in files:
        split = fname.removeprefix("BFCL_v4_").removesuffix(".json")
        for line in (data_dir / fname).read_text().splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            for f in entry["function"]:
                name = f["name"].replace(".", "_")
                if name in seen or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                    continue
                seen.add(name)
                tools.append(ToolSchema(
                    name=name, description=_clean_desc(f["description"]), parameters=_params(f.get("parameters")),
                    family=f"single:{name}", source=f"bfcl-v4:{split}/{entry['id']}@{commit[:7]}",
                ))
    return tools


# --------------------------------------------------------------------------- tau-bench

def _get_info_literal(source: str) -> dict[str, Any] | None:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "get_info":
            for stmt in ast.walk(node):
                if isinstance(stmt, ast.Return) and stmt.value is not None:
                    return ast.literal_eval(stmt.value)
    return None


def load_tau(repo_dir: Path, commit: str) -> list[ToolSchema]:
    tools = []
    skip = {"think", "calculate", "transfer_to_human_agents"}  # meta-tools, not domain actions
    for domain in ("airline", "retail"):
        for path in sorted((repo_dir / "tau_bench" / "envs" / domain / "tools").glob("*.py")):
            if path.name == "__init__.py":
                continue
            info = _get_info_literal(path.read_text())
            if not info:
                continue
            f = info["function"]
            if f["name"] in skip:
                continue
            tools.append(ToolSchema(
                name=f["name"], description=_clean_desc(f["description"]), parameters=_params(f.get("parameters")),
                family=f"tau:{domain}", source=f"tau-bench:{domain}@{commit[:7]}",
            ))
    return tools


# --------------------------------------------------------------------------- GitHub MCP server

GITHUB_FAMILY_RULES = [
    ("pull_request|_review|review_|merge_|request_copilot_review|resolve_review", "github:pull_requests"),
    ("issue|sub_issue|label", "github:issues"),
    ("notification", "github:notifications"),
    ("gist", "github:gists"),
    ("actions|job_logs|workflow", "github:actions"),
    ("code_scanning|dependabot|secret_scanning|security_advisor|code_quality", "github:security"),
    ("branch|commit|file|repositor|tag|release|push_files|fork|star|tree|blame", "github:repos"),
    ("discussion", "github:discussions"),
]
GITHUB_SKIP = re.compile(r"_output$|_ff_|automation|copilot|^ui_get$|^get_me$|projects_|custom_properties|ruleset")


def github_documented_tools(readme: Path) -> set[str]:
    """Tools listed in the server README (`- **name** - ...`): the standard, non-feature-flagged set."""
    return set(re.findall(r"^- \*\*([a-z_]+)\*\* - ", readme.read_text(), re.M))


def load_github_mcp(snap_dir: Path, commit: str, documented: set[str] | None = None) -> list[ToolSchema]:
    """Load tool snapshots. If `documented` is given, keep only those tools: granular/insiders tools are
    opt-in feature flags and would otherwise duplicate the consolidated tools (e.g. create_issue vs issue_write)."""
    tools, seen = [], set()
    for path in sorted(snap_dir.glob("*.snap")):
        name = path.stem
        if GITHUB_SKIP.search(name) or (documented is not None and name not in documented):
            continue
        family = next((fam for pat, fam in GITHUB_FAMILY_RULES if re.search(pat, name)), None)
        if family is None:
            continue
        snap = json.loads(path.read_text())
        if snap.get("name", name) in seen:  # same tool snapshotted under two files
            continue
        seen.add(snap.get("name", name))
        tools.append(ToolSchema(
            name=snap.get("name", name), description=_clean_desc(snap.get("description", "")),
            parameters=_params(snap.get("inputSchema")), family=family,
            source=f"github-mcp-server:__toolsnaps__@{commit[:7]}",
        ))
    return tools


def domain(family: str) -> str:
    """Coarse domain used for low density: all GitHub families are one domain."""
    kind, _, rest = family.partition(":")
    return "github" if kind == "github" else family


def dedupe_names(tools: list[ToolSchema]) -> tuple[list[ToolSchema], list[dict[str, str]]]:
    """Make names unique across sources; log each rename.

    Singletons that clash with a family tool are dropped (families matter more);
    clashes between family tools are resolved by prefixing the family's short name.
    """
    family_names = {t.name for t in tools if not t.family.startswith("single:")}
    tools = [t for t in tools if not (t.family.startswith("single:") and t.name in family_names)]
    counts: dict[str, int] = {}
    for t in tools:
        counts[t.name] = counts.get(t.name, 0) + 1
    renames, out = [], []
    for t in tools:
        if counts[t.name] > 1:
            prefix = t.family.split(":")[-1]
            new = f"{prefix}_{t.name}"
            renames.append({"old": t.name, "new": new, "family": t.family, "source": t.source})
            t = t.model_copy(update={"name": new})
        out.append(t)
    return out, renames
