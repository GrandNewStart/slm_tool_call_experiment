import pytest

from slmtools.matching import args_mismatches, resolve_example, value_matches

SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "priority": {"type": "integer", "default": 1},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"},
        "doors": {"type": "array", "items": {"type": "string", "enum": ["driver", "passenger"]}},
        "updates": {"type": "object", "properties": {"title": {"type": "string"}, "priority": {"type": "integer"}}},
    },
}


@pytest.mark.parametrize("pred,gold,ok", [
    ({"title": "VPN drops hourly", "priority": 5}, {"title": "vpn drops hourly.", "priority": 5}, True),
    ({"title": "x", "priority": 5.0}, {"title": "x", "priority": 5}, True),
    ({"title": "x", "priority": "5"}, {"title": "x", "priority": 5}, False),  # type error
    ({"title": "x", "priority": 1}, {"title": "x"}, True),  # extra arg equal to default
    ({"title": "x", "priority": 3}, {"title": "x"}, False),  # extra arg not default
    ({"title": "x"}, {"title": "x", "priority": {"$optional": 1}}, True),
    ({}, {"title": "x"}, False),  # missing required gold arg
    ({"unit": "Fahrenheit"}, {"unit": "fahrenheit"}, False),  # enum is case-sensitive
    ({"unit": "fahrenheit"}, {"unit": "fahrenheit"}, True),
    ({"doors": ["passenger", "driver"]}, {"doors": ["driver", "passenger"]}, True),  # order-insensitive
    ({"doors": ["driver"]}, {"doors": ["driver", "passenger"]}, False),
    ({"title": "Congrats to the team!"}, {"title": {"$contains": ["congrats"]}}, True),
    ({"title": "anything"}, {"title": {"$free": True}}, True),
    ({}, {"title": {"$free": True}}, True),
    ({"title": "a"}, {"title": {"$any": ["a", "b"]}}, True),
    ({"updates": {"title": "New"}}, {"updates": {"title": "new"}}, True),
    ({"updates": {"title": "New", "priority": 4}}, {"updates": {"title": "new"}}, False),  # retracted value kept
    ({"title": "MSFT"}, {"title": {"$exact": "MSFT"}}, True),
    ({"title": "msft"}, {"title": {"$exact": "MSFT"}}, False),
])
def test_args(pred, gold, ok):
    assert (not args_mismatches(pred, gold, SCHEMA)) is ok


def test_bool_is_not_number():
    assert not value_matches(True, 1)
    assert not value_matches(1, True)


def test_resolve_example():
    assert resolve_example({"a": {"$any": [1, 2]}, "b": {"$free": True}, "c": {"$contains": ["x", "y"]}}) == {"a": 1, "c": "x y"}


def test_empty_extra_args_count_as_omitted():
    schema = {"properties": {"title": {"type": "string"}, "reviewers": {"type": "array"}, "draft": {"type": "boolean"}}}
    assert args_mismatches({"title": "x", "reviewers": [], "draft": None}, {"title": "x"}, schema) == []
    assert args_mismatches({"title": "x", "draft": False}, {"title": "x"}, schema) == ["draft"]  # not empty
    assert args_mismatches({"title": "x", "bogus": None}, {"title": "x"}, schema) == ["bogus"]  # not in schema
