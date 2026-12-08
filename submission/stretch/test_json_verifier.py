"""S3: behavior tests for a standalone JSON output contract."""

import pytest


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity":12}', 12),
    (' \n {"net_quantity": -7} \t', -7),
    ('{"net_quantity":0}', 0),
    ('{"net_quantity":12345678901234567890}', 12345678901234567890),
])
def test_accepts_exact_integer_answer(text, answer):
    from submission.stretch.json_verifier import score_json
    assert score_json(text, answer) == 1.0


@pytest.mark.parametrize("text", [
    '{"net_quantity":11}',                         # wrong value
    '{"net_quantity":false}', '{"net_quantity":true}',
    '{"net_quantity":12.0}', '{"net_quantity":1.2e1}',
    '{"net_quantity":"12"}', '{"net_quantity":null}',
    '{"net_quantity":99,"net_quantity":12}',      # last-key-wins exploit
    '{"net_quantity":12,"net_quantity":12}',      # equal duplicates also forbidden
    r'{"net_quantity":99,"net_\u0071uantity":12}', # escaped duplicate
    '{"net_quantity":12,"extra":0}', '{}',
    '[{"net_quantity":12}]', '12',
    '{"net_quantity":NaN}', '{"net_quantity":Infinity}',
    '{"net_quantity":-Infinity}',
    '{"net_quantity":12,}', '{"net_quantity":012}',
    '```json\n{"net_quantity":12}\n```',
    '{"net_quantity":12}\nĐáp số: 12',
    '{"net_quantity":12}{"net_quantity":12}', '', None,
])
def test_rejects_schema_format_and_value_exploits(text):
    from submission.stretch.json_verifier import score_json
    assert score_json(text, 12) == 0.0


def test_bool_does_not_match_integer_zero_or_one():
    from submission.stretch.json_verifier import score_json
    assert score_json('{"net_quantity":true}', 1) == 0.0
    assert score_json('{"net_quantity":false}', 0) == 0.0


def test_truncation_rejects_even_parseable_json():
    from submission.stretch.json_verifier import score_json
    assert score_json('{"net_quantity":12}', 12, truncated=True) == 0.0


@pytest.mark.parametrize("answer,truncated", [(True, False), (12.0, False), ('12', False), (12, 1)])
def test_invalid_caller_metadata_raises(answer, truncated):
    from submission.stretch.json_verifier import score_json
    with pytest.raises(ValueError):
        score_json('{"net_quantity":12}', answer, truncated)
