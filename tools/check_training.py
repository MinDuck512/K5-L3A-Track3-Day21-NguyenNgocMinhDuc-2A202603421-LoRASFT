"""Check saved LoRA tensors and training metadata without running the dev benchmark."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from labkit import data

ap = argparse.ArgumentParser()
ap.add_argument('--adapter', required=True)
ap.add_argument('--meta', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
directory = ROOT / a.adapter
meta = json.loads((ROOT / a.meta).read_text(encoding='utf-8'))
saved_meta = json.loads((directory / 'train_meta.json').read_text(encoding='utf-8'))
config = json.loads((directory / 'adapter_config.json').read_text(encoding='utf-8'))
assert meta == saved_meta, 'results metadata differs from saved adapter metadata'
assert config['r'] == meta['config']['r']
assert config['lora_alpha'] == meta['config']['alpha']
assert config['base_model_name_or_path'] == meta['config']['model_id']
assert math.isfinite(meta['training_loss'])
assert all(math.isfinite(x['loss']) for x in meta['loss_log'])
assert meta['optimizer_steps'] == meta['steps'] > 0
assert meta['wall_s'] > 0

pool, _ = data.load_pool()
rows = [r for p in pool if p['contract'] in meta['config']['contracts'] for r in data.decision_rows(p)]
data.assert_no_leak(rows, data.load_tasks())
expected_rows = min(len(rows), meta['config']['max_rows'] or len(rows))
assert meta['dataset']['rows'] == expected_rows

weights = directory / 'adapter_model.safetensors'
numel, tensors, updated_b = 0, 0, 0
with safe_open(str(weights), framework='pt', device='cpu') as f:
    for name in f.keys():
        value = f.get_tensor(name)
        assert torch.isfinite(value).all().item(), f'nonfinite tensor: {name}'
        assert 'lora_A' in name or 'lora_B' in name, f'unexpected trainable tensor: {name}'
        numel += value.numel()
        tensors += 1
        if 'lora_B' in name and torch.count_nonzero(value).item():
            updated_b += 1
assert numel == meta['trainable_params']
assert updated_b > 0, 'all LoRA B matrices remain at their zero initialization'
with weights.open('rb') as f:
    digest = hashlib.file_digest(f, 'sha256').hexdigest()
result = {
    'adapter': a.adapter, 'metadata': a.meta, 'valid': True,
    'rows': expected_rows, 'optimizer_steps': meta['optimizer_steps'],
    'training_loss': meta['training_loss'], 'all_losses_finite': True,
    'all_tensors_finite': True, 'tensors': tensors, 'trainable_params': numel,
    'nonzero_lora_b_matrices': updated_b, 'no_dev_tasks_in_training': True,
    'adapter_sha256': digest,
}
(ROOT / a.out).write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps(result, indent=2))
