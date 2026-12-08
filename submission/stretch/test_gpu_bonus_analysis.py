"""Guard denominators, group accounting and comparable reward measurements."""

import pytest


def test_rescores_same_outputs_with_both_verifiers():
    from submission.stretch.gpu_bonus_analysis import completion_summary
    rows = [
        {'text': 'Đáp số: 12', 'answer': '12', 'truncated': False},
        {'text': 'Đáp số: 0x12', 'answer': '12', 'truncated': False},
        {'text': 'Đáp số: 12', 'answer': '12', 'truncated': True},
        {'text': 'Đáp số: 13', 'answer': '12', 'truncated': False},
    ]
    result = completion_summary(rows)
    assert result == {'completions': 4, 'weak_accepted': 3, 'c1_accepted': 1,
                      'weak_rate': 0.75, 'c1_rate': 0.25,
                      'format_rate': 0.75, 'truncated_rate': 0.25,
                      'weak_minus_c1': 0.5}


def test_empty_rollouts_are_not_silently_reported_as_zero_accuracy():
    from submission.stretch.gpu_bonus_analysis import completion_summary
    with pytest.raises(ValueError):
        completion_summary([])


def test_counts_extra_generation_discard_and_fallback_separately():
    from submission.stretch.gpu_bonus_analysis import sampling_summary
    events = [
        {'need': 2, 'rounds': 2, 'round_groups': [2, 1],
         'groups_generated': 3, 'kept': [0, 2], 'filled': [], 'signal_rate': 1.0},
        {'need': 2, 'rounds': 3, 'round_groups': [2, 1, 1],
         'groups_generated': 4, 'kept': [1], 'filled': [0], 'signal_rate': 0.5},
    ]
    assert sampling_summary(events) == {
        'batches': 2, 'rounds': 5, 'groups_generated': 7,
        'groups_selected': 4, 'signal_kept': 3, 'zero_std_filled': 1,
        'groups_discarded': 3, 'extra_groups_generated': 3,
        'signal_groups_from_extra_rounds': 1,
    }


def test_no_dynamic_sampling_does_not_invent_group_counts():
    from submission.stretch.gpu_bonus_analysis import sampling_summary
    assert sampling_summary(None) is None


@pytest.mark.parametrize('event', [
    {'need': 2, 'rounds': 1, 'round_groups': [2], 'groups_generated': 2,
     'kept': [0, 0], 'filled': []},
    {'need': 2, 'rounds': 1, 'round_groups': [2], 'groups_generated': 2,
     'kept': [0], 'filled': [0]},
    {'need': 2, 'rounds': 1, 'round_groups': [2], 'groups_generated': 2,
     'kept': [0, 2], 'filled': []},
    {'need': 2, 'rounds': 1, 'round_groups': [3], 'groups_generated': 2,
     'kept': [0, 1], 'filled': []},
])
def test_rejects_inconsistent_sampling_evidence(event):
    from submission.stretch.gpu_bonus_analysis import sampling_summary
    with pytest.raises(ValueError):
        sampling_summary([event])


def test_saved_run_hash_is_verified_before_reporting_metrics(tmp_path):
    from submission.stretch.gpu_bonus_analysis import saved_run_summary
    # Wrong declared hash must fail even when the file is present and valid JSONL.
    import json
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    (run_dir/'grpo_log.jsonl').write_text('{}\n', encoding='utf-8')
    (run_dir/'manifest.json').write_text(json.dumps({
        'source': 'own', 'files': {'grpo_log.jsonl': '0'*64}, 'train': {'grpo': {}}
    }), encoding='utf-8')
    with pytest.raises(ValueError, match='hash'):
        saved_run_summary(run_dir, tmp_path/'adapters', 'grpo')


def test_saved_original_baseline_rescores_real_rollouts():
    from submission.stretch.gpu_bonus_analysis import saved_run_summary
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    result = saved_run_summary(root/'results/own', root/'adapters', 'grpo')
    assert result['steps'] == 60
    assert result['raw_all']['completions'] == 960
    assert result['sampling'] is None
    assert result['seed'] == 22


def test_replays_sampling_selection_from_recorded_advantage_groups():
    from submission.stretch.gpu_bonus_analysis import verify_sampling_plans
    rows = [
        {'generation': 1, 'group': 0, 'sample_idx': 0, 'advantage': -0.7},
        {'generation': 1, 'group': 0, 'sample_idx': 1, 'advantage': 0.7},
        {'generation': 1, 'group': 1, 'sample_idx': 0, 'advantage': 0.0},
        {'generation': 1, 'group': 1, 'sample_idx': 1, 'advantage': 0.0},
        {'generation': 2, 'group': 0, 'sample_idx': 0, 'advantage': 0.7},
        {'generation': 2, 'group': 0, 'sample_idx': 1, 'advantage': -0.7},
    ]
    event = {'need': 2, 'rounds': 2, 'round_groups': [2, 1],
             'groups_generated': 3, 'kept': [0, 2], 'filled': [], 'signal_rate': 1.0}
    assert verify_sampling_plans(rows, [event], 2) is True
    with pytest.raises(ValueError, match='replay'):
        verify_sampling_plans(rows, [dict(event, kept=[0, 1])], 2)
