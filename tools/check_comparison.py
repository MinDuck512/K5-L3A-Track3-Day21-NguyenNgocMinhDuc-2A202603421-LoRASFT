"""Recompute CP3 metrics from trials and check the held-out comparison contract."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from labkit.data import load_tasks

R = ROOT / 'results'
tasks = load_tasks()
names = ['base-tool-zero', 'base-tool-few', 'base-sql-few', 'adapted-tool-zero', 'adapted-sql-few']
runs, checked = {}, {}
for name in names:
    run = json.loads((R / f'{name}.json').read_text(encoding='utf-8'))
    expected = sorted(t['task_id'] for t in tasks if t['split'] == 'dev' and t['contract'] == run['contract'])
    train = {t['task_id'] for t in tasks if t['split'] == 'train' and t['contract'] == run['contract']}
    assert run['task_ids'] == expected and run['n_tasks'] == len(expected) == 60
    assert run['k'] == 3 and run['temperature'] == 0.7 and run['label'] == 'live'
    trials = run['trials']
    assert len(trials) == 180
    keys = [(t['task_id'], t['trial']) for t in trials]
    assert len(set(keys)) == len(keys)
    assert set(keys) == {(tid, i) for tid in expected for i in range(3)}
    assert all(isinstance(t['ok'], bool) for t in trials)
    assert all(isinstance(t[k], int) and t[k] >= 0 for t in trials for k in ['prompt_tokens', 'completion_tokens'])
    per = Counter({tid: 0 for tid in expected})
    for trial in trials:
        per[trial['task_id']] += int(trial['ok'])
    solved = sum(per.values())
    reliable = sum(n == 3 for n in per.values())
    tokens = sum(t['prompt_tokens'] + t['completion_tokens'] for t in trials)
    assert run['per_task'] == dict(per)
    assert run['pass1'] == round(solved / len(trials), 4)
    assert run['pass_k'] == round(reliable / len(expected), 4)
    assert run['tokens_per_solved'] == (round(tokens / solved) if solved else None)
    demos = run['demo_task_ids']
    assert set(demos).issubset(train)
    assert len(demos) == (4 if run['mode'] == 'few' else 0)
    if name.startswith('adapted'):
        assert run['adapter_origin'] == 'student' and run['evaluation'] == 'live'
    runs[name] = run
    checked[name] = {'tasks': len(expected), 'trials': len(trials), 'pass_trials': solved,
                     'tasks_passing_all_k': reliable, 'pass1': run['pass1'], 'pass_k': run['pass_k'],
                     'total_tokens': tokens, 'tokens_per_solved': run['tokens_per_solved']}

cmp = json.loads((R / 'compare.json').read_text(encoding='utf-8'))
best = max([runs['base-tool-zero'], runs['base-tool-few']], key=lambda r: r['pass_k'])
adapted = runs['adapted-tool-zero']
rb, ra = runs['base-sql-few'], runs['adapted-sql-few']
assert cmp['trained_contract'] == 'tool' and cmp['k'] == 3
assert cmp['best_base_prompt'] == best['mode']
assert cmp['pass_k'] == {'base_best': best['pass_k'], 'adapted': adapted['pass_k']}
assert cmp['tokens_per_solved'] == {'base_best': best['tokens_per_solved'], 'adapted': adapted['tokens_per_solved']}
assert rb['demo_task_ids'] == ra['demo_task_ids']
assert cmp['regression'] == {'contract': 'sql', 'base': rb['pass_k'], 'adapted': ra['pass_k'],
                              'delta': round(ra['pass_k'] - rb['pass_k'], 4)}
meta = json.loads((R / 'train.json').read_text(encoding='utf-8'))
assert meta['config']['contracts'] == ['tool'], 'SQL regression is not held out from training'
validation = json.loads((R / 'train_validation.json').read_text(encoding='utf-8'))
with (ROOT / 'adapters/n21-lora/adapter_model.safetensors').open('rb') as f:
    digest = hashlib.file_digest(f, 'sha256').hexdigest()
assert digest == validation['adapter_sha256'], 'adapter changed since CP2'
result = {'valid': True, 'k': 3, 'temperature': 0.7, 'same_dev_ids': True,
          'few_shot_from_train_only': True, 'sql_untrained': True,
          'adapter_unchanged_since_cp2': True, 'metrics_recomputed_from_trials': True, 'runs': checked}
(R / 'compare_validation.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps(result, indent=2))
