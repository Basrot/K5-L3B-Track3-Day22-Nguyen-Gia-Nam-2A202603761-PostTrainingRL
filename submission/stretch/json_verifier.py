"""S3: standalone exact JSON contract; does not replace the locked C1 verifier."""

import json


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("Non-standard JSON constant")


def score_json(text: str, answer: int, truncated: bool = False) -> float:
    """Score 1 only for one complete object with exactly net_quantity: int.

    Whitespace around the object is allowed. Extra fields, prose, fences,
    duplicate decoded keys, floats, strings and bools are rejected. A valid
    object is still rejected when truncated. Invalid caller metadata raises
    ValueError; malformed model output scores zero.
    """
    if type(answer) is not int or type(truncated) is not bool:
        raise ValueError("answer must be int and truncated must be bool")
    if not isinstance(text, str) or truncated:
        return 0.0
    try:
        obj = json.loads(text, object_pairs_hook=_unique_object,
                         parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return 0.0
    if (not isinstance(obj, dict) or set(obj) != {"net_quantity"}
            or type(obj["net_quantity"]) is not int):
        return 0.0
    return float(obj["net_quantity"] == answer)
