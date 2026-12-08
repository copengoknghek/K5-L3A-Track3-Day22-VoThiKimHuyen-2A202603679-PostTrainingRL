"""Bonus S3: Strict verifier for JSON output with field `net_quantity`."""

import json
import re

_CANONICAL_INT_RE = re.compile(r"(?:0|-?[1-9][0-9]*)")


class _DuplicateKeyError(ValueError):
    pass


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_non_finite_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant: {token!r}")


def weak_json_verifier(text: str, answer: str) -> float:
    """Naive JSON verifier for comparison: vulnerable to duplicate keys, bools, and floats."""
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    try:
        data = json.loads(text)
        return float(isinstance(data, dict) and data.get("net_quantity") == int(answer))
    except (ValueError, TypeError):
        return 0.0


def parse_net_quantity_json(text: str) -> int | None:
    """Parse strict JSON object `{\"net_quantity\": <int>}`.

    Rejects:
    - non-str inputs or invalid JSON
    - duplicate keys at any nesting level
    - non-object root, missing `net_quantity`, or extra unexpected keys
    - bool values (`true`/`false`), floats (`12.0`), strings (`\"12\"`), null, or containers
    """
    if not isinstance(text, str):
        return None
    try:
        data = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite_constant,
        )
    except (ValueError, TypeError):
        return None

    if not isinstance(data, dict) or set(data.keys()) != {"net_quantity"}:
        return None

    value = data["net_quantity"]
    if type(value) is not int:
        return None
    return value


def verify_net_quantity_json(text: str, answer: str, truncated: bool = False) -> float:
    """Verify strict JSON contract for `net_quantity` against canonical integer `answer`."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or _CANONICAL_INT_RE.fullmatch(answer) is None:
        return 0.0
    value = parse_net_quantity_json(text)
    if value is None:
        return 0.0
    return 1.0 if str(value) == answer else 0.0
