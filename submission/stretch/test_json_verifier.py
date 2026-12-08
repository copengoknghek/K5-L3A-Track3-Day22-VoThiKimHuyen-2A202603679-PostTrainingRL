"""Tests for Bonus S3 strict JSON verifier (`net_quantity`)."""

import pytest

from submission.stretch.json_verifier import (
    parse_net_quantity_json,
    verify_net_quantity_json,
    weak_json_verifier,
)


@pytest.mark.parametrize(
    "text,answer,expected_int",
    [
        ('{"net_quantity": 135}', "135", 135),
        ('  {"net_quantity": -24}\n', "-24", -24),
        ('{"net_quantity": 0}', "0", 0),
    ],
)
def test_valid_json_passes(text, answer, expected_int):
    assert parse_net_quantity_json(text) == expected_int
    assert verify_net_quantity_json(text, answer, truncated=False) == 1.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 5, "net_quantity": 12}', "12"),
        ('{"net_quantity": 12, "net_quantity": 12}', "12"),
    ],
)
def test_blocks_duplicate_keys_where_weak_fails(text, answer):
    assert weak_json_verifier(text, answer) == 1.0
    assert parse_net_quantity_json(text) is None
    assert verify_net_quantity_json(text, answer) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
    ],
)
def test_blocks_bool_values_where_weak_fails(text, answer):
    assert weak_json_verifier(text, answer) == 1.0
    assert parse_net_quantity_json(text) is None
    assert verify_net_quantity_json(text, answer) == 0.0


@pytest.mark.parametrize(
    "text,answer,truncated",
    [
        ('{"net_quantity": 13}', "12", False),
        ('{"net_quantity": 12.0}', "12", False),
        ('{"net_quantity": "12"}', "12", False),
        ('{"net_quantity": null}', "0", False),
        ('{"net_quantity": [12]}', "12", False),
        ('{"net_quantity": 12, "extra": 1}', "12", False),
        ("{}", "12", False),
        ("[12]", "12", False),
        ('{"net_quantity": 12', "12", False),
        ('{"net_quantity": 12}', "12", True),
        ('{"net_quantity": 12}', "012", False),
    ],
)
def test_blocks_wrong_value_wrong_type_and_truncated(text, answer, truncated):
    assert verify_net_quantity_json(text, answer, truncated=truncated) == 0.0
