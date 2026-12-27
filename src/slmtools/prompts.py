"""Load and render the verbatim prompt templates in prompts/.

Templates use `{PLACEHOLDER}` markers but are filled with str.replace, not str.format,
because the templates themselves contain literal JSON braces.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"


@cache
def load(name: str, version: str | None = None) -> str:
    """Load prompts/<name>.txt, or prompts/<version>/<name>.txt for an archived version (e.g. v0)."""
    folder = PROMPT_DIR / version if version else PROMPT_DIR
    return (folder / f"{name}.txt").read_text().rstrip("\n")


def render(name: str, version: str | None = None, **values: str) -> str:
    text = load(name, version)
    for key, value in values.items():
        marker = "{" + key + "}"
        if marker not in text:
            raise KeyError(f"placeholder {marker} not in prompts/{name}.txt")
        text = text.replace(marker, value)
    return text


def arm_a_system(full_schemas: str) -> str:
    return render("arm_a", FULL_JSON_SCHEMAS=full_schemas)


def router_system(coarse_lines: str) -> str:
    return render("router", COARSE_SCHEMA_LINES=coarse_lines)


def validator_b_system(full_schemas: str, version: str | None = None) -> str:
    return render("validator_b", version, FULL_JSON_SCHEMAS=full_schemas)


def validator_c_system(subset_schemas: str, version: str | None = None) -> str:
    return render("validator_c", version, SUBSET_JSON_SCHEMAS_1_PLUS_K=subset_schemas)


def validator_user(user_request: str, router_output_json: str) -> str:
    return render(
        "validator_user",
        LATEST_USER_TURN_OR_CONDENSED_GOAL=user_request,
        ROUTER_OUTPUT_JSON=router_output_json,
    )
