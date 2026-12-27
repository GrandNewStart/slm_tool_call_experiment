from pathlib import Path

import pytest

from slmtools.catalog.build import Catalog
from slmtools.dataset.generate import Generator, fill
from slmtools.dataset.validate import check_case, check_specs

ROOT = Path(__file__).resolve().parents[1]
CAT = ROOT / "data" / "catalog" / "catalog.jsonl"
pytestmark = pytest.mark.skipif(not CAT.exists(), reason="catalog not built")


@pytest.fixture(scope="module")
def gen():
    return Generator.from_files(Catalog.load(CAT), ROOT / "data" / "specs", seed=11)


def test_fill_keeps_types_and_fills_keys():
    assert fill({"id": "{x}", "{k}": "v{x}"}, {"x": 5, "k": "key"}) == {"id": 5, "key": "v5"}


def test_specs_valid(gen):
    assert check_specs(gen) == []


@pytest.mark.parametrize("task", ["single", "near_miss", "arg_repair", "abstention"])
@pytest.mark.parametrize("t", [1, 5, 15])
@pytest.mark.parametrize("density", ["low", "high"])
def test_cases_valid(gen, task, t, density):
    for a in gen.anchors[:: 6]:
        case = gen.build_case(a, task, 25, density, t)
        assert check_case(case, gen.cat) == []


def test_arg_repair_uses_setup_and_final(gen):
    a = next(x for x in gen.anchors if x["id"] == "ticket_create")
    c1 = gen.build_case(a, "arg_repair", 10, "high", 1)
    c5 = gen.build_case(a, "arg_repair", 10, "high", 5)
    assert c1.latest_user_turn == a["arg_repair"]["one_turn"]
    assert c5.messages[0].content == a["arg_repair"]["setup"] and c5.latest_user_turn == a["arg_repair"]["final"]


def test_request_is_shared_across_cells(gen):
    a = gen.anchors[0]
    texts = {gen.build_case(a, "single", n, d, t).latest_user_turn
             for n in (10, 25, 50) for d in ("low", "high") for t in (1, 5, 15)}
    assert len(texts) == 1


def test_fillers_never_call_gold_or_trap(gen):
    for a in gen.anchors:
        c = gen.build_case(a, "near_miss", 50, "high", 15)
        called = {m.content for m in c.messages[:-1] if m.role == "assistant"}
        assert not any(f'"tool": "{a["tool"]}"' in x or f'"tool": "{a["near_miss"]["trap"]}"' in x for x in called)


def test_dev_anchors_valid_and_balanced():
    from collections import Counter
    cat = Catalog.load(CAT)
    gen = Generator.from_files(cat, ROOT / "data" / "specs", seed=11, anchors_file="anchors_dev.yaml")
    assert check_specs(gen) == []
    cases = gen.generate([10, 25, 50], ["low", "high"], [1, 5, 15], rotate_t=True)
    assert len(cases) == 25 * 4 * 6
    assert [p for c in cases for p in check_case(c, cat)] == []
    by_anchor = {}
    for c in cases:
        by_anchor.setdefault(c.anchor, set()).add(c.t)
    assert all(len(ts) == 1 for ts in by_anchor.values())
    counts = Counter(next(iter(ts)) for ts in by_anchor.values())
    assert max(counts.values()) - min(counts.values()) <= 1
