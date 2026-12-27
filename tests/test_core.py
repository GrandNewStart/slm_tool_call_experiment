import re
from pathlib import Path

import pytest

from slmtools import prompts
from slmtools.catalog.coarse import coarse_line, full_json_block
from slmtools.parse import parse_output
from slmtools.types import ToolSchema

ROOT = Path(__file__).resolve().parents[1]

ISSUE = ToolSchema(
    name="create_github_issue",
    description="Create a new issue in a GitHub repository. Supports labels and assignees.",
    parameters={
        "type": "object",
        "properties": {
            "repo": {"type": "string"},
            "title": {"type": "string"},
            "body": {"type": "string"},
            "priority": {"type": "string", "enum": ["low", "high"]},
            "assignees": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["title", "repo"],
    },
    family="github_issues",
    source="test",
)


def test_coarse_line_matches_spec_example():
    assert coarse_line(ISSUE) == (
        "create_github_issue(title*, repo*, body, priority, assignees) | Create a new issue in a GitHub repository"
    )


def test_coarse_intent_truncated_to_12_words():
    t = ISSUE.model_copy(update={"intent": " ".join(f"w{i}" for i in range(20))})
    assert len(coarse_line(t).split(" | ")[1].split()) == 12


def test_full_json_block_is_one_line_per_tool():
    assert len(full_json_block([ISSUE, ISSUE]).splitlines()) == 2


@pytest.mark.parametrize(
    "text,mode,status",
    [
        ('{"status": "call", "tool": "x", "arguments": {"a": 1}}', "strict", "call"),
        ('```json\n{"status": "call", "tool": "x", "arguments": {}}\n```', "lenient", "call"),
        ('Sure! {"status": "none", "tool": null, "arguments": null, "reason": "r", "task": "t"} hope that helps',
         "lenient", "none"),
        ('{"status": "reject", "tool": null, "arguments": null, "reason": "r"}', "strict", "reject"),
    ],
)
def test_parse_ok(text, mode, status):
    r = parse_output(text)
    assert r.mode == mode and r.contract_ok and r.call.status == status


def test_parse_keeps_task_field():
    r = parse_output('{"status": "none", "tool": null, "arguments": null, "reason": "r", "task": "book a flight"}')
    assert r.call.task == "book a flight"


@pytest.mark.parametrize(
    "text,mode",
    [
        ("{'status': 'call', 'tool': 'x'}", "failed"),  # single quotes are NOT repaired
        ("no json here", "failed"),
        ('{"status": "maybe"}', "strict"),  # parses but violates the contract
        ('{"status": "call", "arguments": {}}', "strict"),
        ('{"status": "call", "tool": "x", "arguments": [1]}', "strict"),
    ],
)
def test_parse_contract_failures(text, mode):
    r = parse_output(text)
    assert r.mode == mode and not r.contract_ok


def _context_block(heading: str) -> str:
    text = (ROOT / "CONTEXT.md").read_text()
    m = re.search(re.escape(heading) + r"\s*```text\n(.*?)```", text, re.S)
    assert m, heading
    return m.group(1).rstrip("\n")


@pytest.mark.parametrize(
    "heading,name",
    [
        ("#### Arm A: Monolithic Agent", "arm_a"),
        ("#### Arms B & C: Router Agent (Shared)", "router"),
        ("#### Arm B: Stateless Full-Schema Validator (Static Prefix Cached)", "validator_b"),
        ("#### Arm C: Lazy-Loaded Validator", "validator_c"),
        ("#### Validator User Message Format (Arms B & C)", "validator_user"),
    ],
)
def test_prompt_files_match_context_md(heading, name):
    assert prompts.load(name) == _context_block(heading)


def test_render_rejects_unknown_placeholder():
    with pytest.raises(KeyError):
        prompts.render("arm_a", NOPE="x")


@pytest.mark.parametrize("name", ["validator_b", "validator_c"])
def test_v0_validator_prompts_archived(name):
    v0 = prompts.load(name, "v0")
    assert "Unrecoverable/unrelated" in v0 and v0 != prompts.load(name)
    assert "{" in prompts.render(name, "v0", **({"FULL_JSON_SCHEMAS": "X"} if name == "validator_b"
                                              else {"SUBSET_JSON_SCHEMAS_1_PLUS_K": "X"}))
