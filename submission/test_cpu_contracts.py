"""Additional contract tests; run with pytest submission/test_cpu_contracts.py.

These tests cover invalid schemas and state transitions beyond public examples.
They use synthetic inputs, never own GPU evidence.
"""

import pytest

from rlvr.metrics import paired_bootstrap, pass_at_k, summarize


@pytest.mark.parametrize('args', [(4, True, 1), (4, 2, 0), (4, 5, 1), (0, 0, 1)])
def test_pass_at_k_rejects_invalid_domain(args):
    with pytest.raises(ValueError):
        pass_at_k(*args)


def test_bootstrap_constant_delta_and_unequal_family_sizes():
    assert paired_bootstrap({'a': .5, 'b': .5, 'c': .5},
                            {'a': .25, 'b': .25, 'c': .25},
                            {'a': 'one', 'b': 'two', 'c': 'two'}, iters=20) == (.25, .25, .25)


@pytest.mark.parametrize('args', [({}, {}, {}), ({'a': 1}, {'b': 0}, {'a': 'x'}),
                                  ({'a': float('nan')}, {'a': 0}, {'a': 'x'}),
                                  ({'a': True}, {'a': 0}, {'a': 'x'})])
def test_bootstrap_rejects_invalid_pairs(args):
    with pytest.raises(ValueError):
        paired_bootstrap(*args)


def _rows():
    return [dict(checkpoint='toy', family='family', id='task', sample_idx=i,
                 greedy=i == 2, formatted=True, truncated=False, correct=int(i != 1),
                 length=5) for i in range(3)]


def test_summary_keeps_greedy_out_of_pass_at_k():
    result = summarize(_rows(), (1, 2))['toy']
    assert result['pass_at_1'] == .5
    assert result['pass_at_2'] == 1.0
    assert result['greedy_accuracy'] == 1.0


@pytest.mark.parametrize('mutation', ['duplicate', 'missing_greedy', 'missing_sample',
                                      'mixed_family', 'bool_correct', 'negative_length'])
def test_summary_rejects_invalid_groups(mutation):
    rows = _rows()
    if mutation == 'duplicate':
        rows.append(rows[0].copy())
    elif mutation == 'missing_greedy':
        rows.pop()
    elif mutation == 'missing_sample':
        rows = rows[-1:]
    elif mutation == 'mixed_family':
        rows[0]['family'] = 'other'
    elif mutation == 'bool_correct':
        rows[0]['correct'] = True
    else:
        rows[0]['length'] = -1
    with pytest.raises(ValueError):
        summarize(rows, (1,))
