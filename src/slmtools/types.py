"""Core data types shared across the catalog, dataset, arms and evaluation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

TaskType = Literal["single", "near_miss", "arg_repair", "abstention"]
Density = Literal["low", "high"]
Status = Literal["call", "none", "reject"]


class ToolSchema(BaseModel):
    """One tool in the catalog. `parameters` is a JSON Schema object (draft 2020-12 subset)."""

    name: str
    description: str
    parameters: dict[str, Any]
    family: str  # CRUD/API family, used for distractor density and neighbors
    source: str  # provenance key, e.g. "mcp:github@<commit>", "bfcl:live", "tau:airline"
    intent: str | None = None  # curated <=12-word intent for the coarse line; falls back to description

    def full_json(self) -> dict[str, Any]:
        """The schema exactly as shown to models in full-schema contexts."""
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


class Message(BaseModel):
    role: Literal["user", "assistant", "tool"]
    content: str
    tool_name: str | None = None  # for role == "tool"


class ToolCall(BaseModel):
    """The output contract shared by all arms (see CONTEXT.md)."""

    status: Status
    tool: str | None = None
    arguments: dict[str, Any] | None = None
    reason: str | None = None
    task: str | None = None  # router abstentions only (abstention -> validator search)


class Case(BaseModel):
    id: str
    task_type: TaskType
    n: int
    density: Density
    t: int  # number of user turns, including the final scored one
    tools: list[str]  # names of the tools available in this case (the N-subset)
    messages: list[Message]  # full history; the last message is the scored user turn
    gold: ToolCall  # status "call" or "none"; arguments may contain matcher objects (see matching.py)
    alt_gold: list[ToolCall] = Field(default_factory=list)  # other fully-correct calls, if any
    anchor: str = ""  # anchor spec id; the same request is crossed over all (n, density, t) cells
    toolbox_id: str = ""  # hash of the ordered tool list (prefix-cache grouping)
    meta: dict[str, Any] = Field(default_factory=dict)  # trap kind, distractor tool, perturbation, ...

    @property
    def latest_user_turn(self) -> str:
        assert self.messages[-1].role == "user"
        return self.messages[-1].content
