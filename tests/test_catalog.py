from pathlib import Path

import pytest

from slmtools.catalog.build import Catalog
from slmtools.catalog.importers import domain, normalize_schema

CAT = Path(__file__).resolve().parents[1] / "data" / "catalog" / "catalog.jsonl"
pytestmark = pytest.mark.skipif(not CAT.exists(), reason="catalog not built")
SEED = 7


@pytest.fixture(scope="module")
def cat():
    return Catalog.load(CAT)


def test_normalize_bfcl_types():
    s = normalize_schema({"type": "dict", "properties": {"a": {"type": "float"}, "b": {"type": "any"},
                                                          "c": {"type": "tuple", "items": {"type": "int"}}}})
    assert s == {"type": "object", "properties": {"a": {"type": "number"}, "b": {}, "c": {"type": "array", "items": {"type": "integer"}}}}


@pytest.mark.parametrize("gold", ["create_ticket", "retail_get_order_details", "issue_write"])
@pytest.mark.parametrize("density", ["low", "high"])
def test_toolboxes_nested_and_contain_gold(cat, gold, density):
    boxes = {n: set(cat.toolbox(gold, density, n, SEED)) for n in (10, 25, 50)}
    assert all(gold in b and len(b) == n for n, b in boxes.items())
    assert boxes[10] <= boxes[25] <= boxes[50]


@pytest.mark.parametrize("gold", ["create_ticket", "post_tweet", "book_reservation"])
def test_density_contrast(cat, gold):
    for n in (10, 25, 50):
        low = cat.toolbox(gold, "low", n, SEED)
        high = cat.toolbox(gold, "high", n, SEED)
        assert cat.sibling_ratio(low) == 0.0
        assert cat.sibling_ratio(high) >= 0.9
        assert len({domain(cat[t].family) for t in low}) == n  # one tool per domain


def test_required_sibling_comes_first(cat):
    box = cat.toolbox("create_ticket", "high", 10, SEED, required=["edit_ticket"])
    assert "edit_ticket" in box


def test_excluded_never_present(cat):
    for d in ("low", "high"):
        assert "close_ticket" not in cat.toolbox("create_ticket", d, 50, SEED, excluded=["close_ticket"])


def test_gold_position_varies(cat):
    positions = {cat.toolbox(g, "high", 25, SEED).index(g) for g in ("create_ticket", "post_tweet", "book_reservation",
                                                                    "issue_write", "lockDoors")}
    assert len(positions) > 1


def test_deterministic(cat):
    assert cat.toolbox("create_ticket", "low", 25, SEED) == cat.toolbox("create_ticket", "low", 25, SEED)
