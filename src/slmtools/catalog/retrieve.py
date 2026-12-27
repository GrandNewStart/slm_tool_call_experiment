"""Deterministic lexical retrieval over a case's toolbox (Arm C).

- neighbors(tool, k): the k tools in the toolbox most similar to the drafted tool (BM25, query =
  the drafted tool's coarse line).
- search(query, m): the top-m tools for a free-text query (router abstention: `task` + user request).
- resolve_name(name): map a hallucinated tool name to a real one (fuzzy match), if close enough.
Ties are broken by tool name so results never depend on dict order.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi
from rapidfuzz import fuzz, process

from slmtools.catalog.build import tokens
from slmtools.catalog.coarse import coarse_line
from slmtools.types import ToolSchema


def _query_tokens(text: str) -> list[str]:
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).replace("_", " ").lower()
    return [w.rstrip("s") for w in re.findall(r"[a-z]+", text) if len(w) > 2]


class ToolIndex:
    def __init__(self, tools: list[ToolSchema]):
        self.tools = sorted(tools, key=lambda t: t.name)
        self.names = [t.name for t in self.tools]
        self.bm25 = BM25Okapi([sorted(tokens(t)) or ["_"] for t in self.tools])

    def _rank(self, query: list[str], exclude: set[str] = frozenset()) -> list[str]:
        scores = self.bm25.get_scores(query) if query else [0.0] * len(self.tools)
        ranked = sorted(zip(scores, self.names), key=lambda x: (-x[0], x[1]))
        return [n for _, n in ranked if n not in exclude]

    def neighbors(self, tool: str, k: int) -> list[str]:
        if k <= 0:
            return []
        t = self.tools[self.names.index(tool)]
        return self._rank(_query_tokens(coarse_line(t)), exclude={tool})[:k]

    def search(self, query: str, m: int) -> list[str]:
        return self._rank(_query_tokens(query))[:m]

    def resolve_name(self, name: str, cutoff: float) -> str | None:
        if name in self.names:
            return name
        hit = process.extractOne(name, self.names, scorer=fuzz.ratio, score_cutoff=cutoff)
        return hit[0] if hit else None
