"""The transitive JSON parser must preserve attacker-controlled object keys."""

import importlib.metadata

import meteorjson
import orjson
import pytest


def test_transitive_parser_uses_fixed_implementation():
    with pytest.raises(importlib.metadata.PackageNotFoundError):
        importlib.metadata.version("orjson")
    assert orjson.loads is meteorjson.loads
    assert orjson.loads(b'{"admin":false,"group:tkim2bobgfja6gmln7n":true}') == {
        "admin": False,
        "group:tkim2bobgfja6gmln7n": True,
    }
