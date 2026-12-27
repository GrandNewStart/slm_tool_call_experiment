"""Catalog assembly and toolbox (N-subset) construction.

Toolbox design (crossed, nested):
- Every case is built around an anchor (gold) tool `g`. For each (density, N) we build a
  toolbox containing `g`; toolboxes are nested (10 ⊂ 25 ⊂ 50) within a density because
  each is a prefix of one seeded membership sequence.
- HIGH density: the sequence is g, then the case's required siblings (e.g. the near-miss trap
  tool), then the rest of g's family, then other families in whole clusters. Almost every tool
  has a same-family sibling in the set.
- LOW density: the sequence is g, then at most one tool per other *domain*, interleaved with
  diverse singletons. No tool shares a domain with any other tool.
- Membership and presentation order are separate: the order shown to the model is a seeded
  shuffle of the members, so g's position is not confounded with N or density.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from slmtools.catalog.importers import domain
from slmtools.types import Density, ToolSchema

STOP = set("""a an the of for to in on and or by with from into is are be this that it its as at your
given specified specific based using user users which will can returns return get set""".split())
_ALLOWED_TYPES = {"string", "integer", "number", "boolean", "array", "object"}


def tokens(tool: ToolSchema) -> set[str]:
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", tool.name).replace("_", " ")
    words = re.findall(r"[a-z]+", f"{name} {tool.description}".lower())
    return {w.rstrip("s") for w in words if w not in STOP and len(w) > 2}


GENERIC_NAME_WORDS = set("""get calculate calc find fetch retrieve compute estimate check list create update delete
info information details detail data api set add make run perform search lookup by for of the and new top
finder locate generate analysis analyze latest current convert determine upcoming nearby report predict forecast
history time year price content""".split())


def _stem(w: str) -> str:
    for suf in ("ities", "ies", "ing", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def name_topics(tool: ToolSchema) -> set[str]:
    """Non-generic words of the tool name (stemmed): the tool's topic."""
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", tool.name).replace("_", " ").lower()
    return {_stem(w)[:6] for w in re.findall(r"[a-z]+", name) if w not in GENERIC_NAME_WORDS and len(w) > 2}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _singleton_ok(t: ToolSchema) -> bool:
    props = t.parameters.get("properties", {})
    if not (1 <= len(props) <= 10) or len(t.description.split()) < 6:
        return False
    if not t.description.isascii() or not t.name.isascii():
        return False
    return all(isinstance(p, dict) and p.get("type") in _ALLOWED_TYPES for p in props.values())


def check_singletons(pool: list[ToolSchema], singles: list[ToolSchema], max_sim: float = 0.15) -> list[str]:
    """Automatic diversity checks for the curated singleton list; returns human-readable problems."""
    problems = []
    fam = [t for t in pool if not t.family.startswith("single:")]
    fam_topics = {}
    for t in fam:
        for w in name_topics(t):
            fam_topics.setdefault(w, t.name)
    for i, a in enumerate(singles):
        if not _singleton_ok(a):
            problems.append(f"{a.name}: fails eligibility (params/description/types)")
        for w in name_topics(a) & fam_topics.keys():
            problems.append(f"{a.name}: name topic '{w}' shared with family tool {fam_topics[w]}")
        ta = tokens(a)
        for f in fam:
            if jaccard(ta, tokens(f)) >= max_sim:
                problems.append(f"{a.name}: description similar to family tool {f.name}")
        for b in singles[i + 1:]:
            if name_topics(a) & name_topics(b):
                problems.append(f"{a.name} / {b.name}: shared name topic {name_topics(a) & name_topics(b)}")
            if jaccard(ta, tokens(b)) >= max_sim:
                problems.append(f"{a.name} / {b.name}: similar descriptions")
    return problems


class Catalog:
    def __init__(self, tools: Iterable[ToolSchema]):
        self.tools: dict[str, ToolSchema] = {}
        for t in tools:
            if t.name in self.tools:
                raise ValueError(f"duplicate tool name {t.name}")
            self.tools[t.name] = t
        self.by_family: dict[str, list[str]] = defaultdict(list)
        for t in self.tools.values():
            self.by_family[t.family].append(t.name)

    def __getitem__(self, name: str) -> ToolSchema:
        return self.tools[name]

    @classmethod
    def load(cls, path: Path) -> "Catalog":
        return cls(ToolSchema.model_validate_json(line) for line in path.read_text().splitlines() if line.strip())

    def save(self, path: Path) -> None:
        path.write_text("".join(t.model_dump_json() + "\n" for t in self.tools.values()))

    @property
    def families(self) -> list[str]:
        return sorted(f for f in self.by_family if not f.startswith("single:"))

    @property
    def singletons(self) -> list[str]:
        return sorted(n for n, t in self.tools.items() if t.family.startswith("single:"))

    # ------------------------------------------------------------------ toolboxes

    def membership_sequence(self, gold: str, density: Density, seed: int, required: list[str] = (),
                            excluded: Iterable[str] = (), preferred: Iterable[str] = ()) -> list[str]:
        """Ordered membership sequence; a toolbox of size N is its first N entries.

        `required` tools come right after `gold` (HIGH only: they must be same-family siblings).
        `excluded` tools never appear (e.g. tools that would make an abstention case answerable).
        `preferred` tools are used first as a domain's representative / family's head (anchors,
        so that tool-noise filler turns have tools to call).
        """
        rng = random.Random(_seed(seed, gold, density))
        excluded = set(excluded)
        preferred = [p for p in preferred if p not in excluded]
        g = self[gold]
        seq = [gold]

        def order(names: list[str]) -> list[str]:
            names = [n for n in names if n not in excluded and n not in seq]
            rng.shuffle(names)
            pref = [n for n in preferred if n in names]
            return pref + [n for n in names if n not in pref]

        if density == "high":
            for r in required:
                if self[r].family != g.family:
                    raise ValueError(f"required tool {r} is not a sibling of {gold}")
                seq.append(r)
            seq += order(self.by_family[g.family])
            others = [f for f in self.families if f != g.family]
            rng.shuffle(others)
            for fam in others:
                seq += order(self.by_family[fam])
        else:
            if required:
                raise ValueError("LOW density cannot require same-family siblings")
            other_domains = sorted({domain(f) for f in self.families} - {domain(g.family)})
            rng.shuffle(other_domains)
            reps = []
            for d in other_domains:
                members = [n for f in self.families if domain(f) == d for n in self.by_family[f]]
                ordered = order(members)
                if ordered:
                    reps.append(ordered[0])
            singles = order(self.singletons)
            # Interleave: domain representatives and singletons alternate, so every N mixes both.
            for i in range(max(len(reps), len(singles))):
                if i < len(reps):
                    seq.append(reps[i])
                if i < len(singles):
                    seq.append(singles[i])
        return seq

    def toolbox(self, gold: str, density: Density, n: int, seed: int, **kw) -> list[str]:
        seq = self.membership_sequence(gold, density, seed, **kw)
        if len(seq) < n:
            raise ValueError(f"only {len(seq)} tools available for {gold}/{density}")
        # Presentation order: a seeded shuffle keyed on (gold, density, n), so the gold tool's position is
        # random and not tied to N or density. It is NOT keyed on membership alone: 3 of the 547 distinct
        # tool sets in the test set reach the same members from different (gold, density, n) and get
        # different orders (553 toolbox ids). Left as is; the test set is frozen.
        members = sorted(seq[:n])
        random.Random(_seed(seed, gold, density, n, "order")).shuffle(members)
        return members

    def sibling_ratio(self, names: list[str]) -> float:
        """Fraction of tools that share a family with at least one other tool in the set."""
        fams = defaultdict(int)
        for n in names:
            fams[self[n].family] += 1
        return sum(fams[self[n].family] > 1 for n in names) / len(names)


def _seed(*parts) -> int:
    return int(hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:12], 16)
