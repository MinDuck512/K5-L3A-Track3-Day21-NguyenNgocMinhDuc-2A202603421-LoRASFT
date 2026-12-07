"""Record the actual local runtime before the LogiX training run."""
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / 'results'
out.mkdir(exist_ok=True)
assert torch.cuda.is_available(), 'CUDA is unavailable; do not silently train on CPU.'
prop = torch.cuda.get_device_properties(0)
free, total = torch.cuda.mem_get_info()
packages = ['torch', 'transformers', 'peft', 'accelerate', 'tokenizers', 'safetensors', 'numpy', 'pytest', 'gguf', 'kernels']
record = {
    'recorded_at': datetime.now(timezone(timedelta(hours=7))).isoformat(),
    'timezone': 'Asia/Saigon',
    'python': sys.version,
    'platform': platform.platform(),
    'packages': {name: importlib.metadata.version(name) for name in packages},
    'cuda_runtime': torch.version.cuda,
    'use_hub_kernels': os.environ.get('USE_HUB_KERNELS', 'YES'),
    'compatibility_patch': 'results/runtime_patch.json' if (out / 'runtime_patch.json').exists() else None,
    'gpu': prop.name,
    'compute_capability': list(torch.cuda.get_device_capability()),
    'gpu_memory_bytes': prop.total_memory,
    'gpu_free_bytes_before_train': free,
    'ram_bytes': psutil.virtual_memory().total,
    'llama_cpp_tag': 'b12977',
    'llama_cpp_commit': subprocess.check_output(['git', '-C', str(ROOT / '.llama.cpp'), 'rev-parse', 'HEAD'], text=True).strip(),
}
(out / 'environment.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
(out / 'requirements-lock.txt').write_text(freeze, encoding='utf-8')
print(json.dumps(record, ensure_ascii=False, indent=2))
