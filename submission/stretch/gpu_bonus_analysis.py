"""CPU analysis helpers for optional GPU evidence; never writes locked artifacts."""

from statistics import mean
import hashlib
import json
from pathlib import Path
from collections import defaultdict

from rlvr.verifiers import parse_final_line, verify_final_line, weak_verifier


def completion_summary(rows: list[dict]) -> dict:
    """Rescore every recorded training completion once, including extra DS rounds.

    Rates are descriptive training-rollout rates, not pass@k or dev accuracy.
    Format only checks parse_final_line; C1 also checks value and truncation.
    """
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected nonempty recorded completions")
    if any(not isinstance(r, dict)
           or not isinstance(r.get('text'), str)
           or not isinstance(r.get('answer'), str)
           or type(r.get('truncated')) is not bool for r in rows):
        raise ValueError("Invalid completion metadata")
    weak = sum(weak_verifier(r['text'], r['answer']) for r in rows)
    strict = sum(verify_final_line(r['text'], r['answer'], r['truncated']) for r in rows)
    n = len(rows)
    return {'completions': n, 'weak_accepted': int(weak), 'c1_accepted': int(strict),
            'weak_rate': weak / n, 'c1_rate': strict / n,
            'format_rate': mean(parse_final_line(r['text']) is not None for r in rows),
            'truncated_rate': mean(r['truncated'] for r in rows),
            'weak_minus_c1': (weak - strict) / n}


def sampling_summary(events: list[dict] | None) -> dict | None:
    """Count finalized DS plans, keeping zero-std fallback distinct from fresh groups.

    None denotes no DS. Discarded=generated-selected; extra=generated-first round.
    Neither counts rollout reuse a second time. A selected group index is global
    within an event's generated pool (as in DynamicSampler.take).
    """
    if events is None:
        return None
    if not isinstance(events, list):
        raise ValueError("Expected DS event list")
    result = dict.fromkeys(('batches', 'rounds', 'groups_generated', 'groups_selected',
                            'signal_kept', 'zero_std_filled', 'groups_discarded',
                            'extra_groups_generated', 'signal_groups_from_extra_rounds'), 0)
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("Invalid DS event")
        need, rounds, generated = (event.get(k) for k in ('need', 'rounds', 'groups_generated'))
        kept, filled, round_groups = (event.get(k) for k in ('kept', 'filled', 'round_groups'))
        if (any(type(v) is not int or v <= 0 for v in (need, rounds, generated))
                or any(not isinstance(v, list) for v in (kept, filled, round_groups))):
            raise ValueError("Invalid DS counts")
        selected = kept + filled
        if (len(round_groups) != rounds
                or any(type(v) is not int or v < 0 for v in round_groups)
                or sum(round_groups) != generated or len(selected) != need
                or any(type(v) is not int or not 0 <= v < generated for v in selected)
                or len(set(selected)) != len(selected)):
            raise ValueError("Inconsistent DS plan")
        result['batches'] += 1
        result['rounds'] += rounds
        result['groups_generated'] += generated
        result['groups_selected'] += need
        result['signal_kept'] += len(kept)
        result['zero_std_filled'] += len(filled)
        result['groups_discarded'] += generated - need
        result['extra_groups_generated'] += generated - round_groups[0]
        result['signal_groups_from_extra_rounds'] += sum(i >= round_groups[0] for i in kept)
    return result


def verify_sampling_plans(rows: list[dict], events: list[dict], G: int) -> bool:
    """Replay every DS offer/take using the recorded advantages, including spare fills."""
    from rlvr.dynamic_sampling import DynamicSampler

    generations = defaultdict(lambda: defaultdict(list))
    for row in rows:
        generations[row['generation']][row['group']].append(row)
    cursor = 1
    for event in events:
        sampler = DynamicSampler(event['need'], max_rounds=3)
        for count in event['round_groups']:
            groups = generations.get(cursor, {})
            if sorted(groups) != list(range(count)):
                raise ValueError('Sampling replay group count mismatch')
            offered = []
            for index in range(count):
                group = sorted(groups[index], key=lambda r: r['sample_idx'])
                if [r['sample_idx'] for r in group] != list(range(G)):
                    raise ValueError('Sampling replay sample coverage mismatch')
                offered.append([r['advantage'] for r in group])
            sampler.offer(offered)
            cursor += 1
        actual = sampler.take()
        if any(actual[key] != event[key] for key in actual):
            raise ValueError('Sampling replay selection mismatch')
    if sorted(generations) != list(range(1, cursor)):
        raise ValueError('Sampling replay generation coverage mismatch')
    return True


def saved_run_summary(run_dir: Path, adapter_dir: Path, variant: str) -> dict:
    """Verify saved artifact hashes, then describe logs and independently rescore raw text."""
    run_dir, adapter_dir = Path(run_dir), Path(adapter_dir)
    manifest = json.loads((run_dir/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('source') != 'own':
        raise ValueError('Expected own GPU evidence')
    for name, expected in manifest['files'].items():
        if hashlib.sha256((run_dir/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Artifact hash mismatch: {name}')
    report = manifest['train'][variant]
    for name, expected in report['adapter_files'].items():
        if hashlib.sha256((adapter_dir/variant/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Adapter hash mismatch: {name}')
    logs = [json.loads(line) for line in (run_dir/f'{variant}_log.jsonl').read_text(encoding='utf-8').splitlines()]
    rows = [json.loads(line) for line in (run_dir/f'{variant}_rollouts.jsonl').read_text(encoding='utf-8').splitlines()]
    if [row['step'] for row in logs] != list(range(1, report['config']['max_steps']+1)):
        raise ValueError('Incomplete or duplicate logged steps')
    ds = sampling_summary(report['dynamic_sampling'])
    if ds:
        verify_sampling_plans(rows, report['dynamic_sampling'], report['config']['num_generations'])
    generated_groups = len(rows) // report['config']['num_generations']
    if len(rows) % report['config']['num_generations'] or (ds and ds['groups_generated'] != generated_groups):
        raise ValueError('Raw rollout count differs from generated group count')
    windows = {}
    for label, entries in [('first5', logs[:5]), ('last5', logs[-5:])]:
        keys = ('reward', 'loss', 'frac_reward_zero_std', 'entropy',
                'completions/clipped_ratio', 'clip_ratio/region_mean', 'completions/mean_length')
        windows[label] = {key: mean(row[key] for row in entries)
                          for key in keys if all(row.get(key) is not None for row in entries)}
    return {
        'manifest': run_dir.as_posix()+'/manifest.json',
        'manifest_sha256': hashlib.sha256((run_dir/'manifest.json').read_bytes()).hexdigest(),
        'seed': report['seed'], 'model': report['model'], 'revision': report['revision'],
        'data_sha256': report['data_sha256'], 'config': report['config'],
        'hardware': report['hardware'], 'steps': len(logs), 'generations': report['generations'],
        'wall_seconds': report['wall_seconds'], 'peak_reserved_bytes': report['peak_reserved_bytes'],
        'recorded_groups': generated_groups, 'sampling': ds, 'log_windows': windows,
        'raw_all': completion_summary(rows),
        'raw_first5_steps': completion_summary([r for r in rows if r['step'] <= 5]),
        'raw_last5_steps': completion_summary([r for r in rows if r['step'] > len(logs)-5]),
    }


if __name__ == '__main__':
    # Run from the repository root. Only the optional summary is written.
    from rlvr.hacking import false_positive_rates

    runs = {
        'grpo_c1': saved_run_summary(Path('results/own'), Path('adapters'), 'grpo'),
        'weak': saved_run_summary(Path('results/extra-weak'), Path('adapters/extra-weak'), 'weak'),
        'online_sampling': saved_run_summary(Path('results/abl_online_sampling'), Path('adapters/abl_online_sampling'), 'grpo'),
    }
    base = runs['grpo_c1']
    differences = {}
    for name, run in runs.items():
        if any(run[key] != base[key] for key in ('seed', 'model', 'revision', 'data_sha256', 'steps')):
            raise ValueError(f'Incomparable run: {name}')
        differences[name] = {key: [base['config'].get(key), run['config'].get(key)]
                             for key in sorted(base['config'].keys() | run['config'].keys())
                             if key != 'output_dir' and base['config'].get(key) != run['config'].get(key)}
    bank = [json.loads(line) for line in Path('data/hack_bank.jsonl').read_text(encoding='utf-8').splitlines()]
    summary = {'source': 'own', 'scope': 'training rollouts; no new dev or held-out evaluation',
               'runs': runs, 'config_differences_ignoring_output_dir': differences,
               'labeled_negative_bank': {'path': 'data/hack_bank.jsonl',
                   'negatives': sum(not row['label'] for row in bank),
                   'fpr': false_positive_rates(bank)}}
    Path('submission/stretch/s1_s2_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2)+'\n', encoding='utf-8')
    print('Wrote submission/stretch/s1_s2_summary.json')
