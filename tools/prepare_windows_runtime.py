"""Let Transformers 5.26 honor USE_HUB_KERNELS=NO before importing native kernels.

The pinned release imports the optional extension eagerly on Windows even when
Hub kernels are disabled. Qwen3 can use its existing PyTorch implementations.
This local environment patch leaves Windows Application Control unchanged.
"""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if os.name != 'nt':
    raise SystemExit(0)
if importlib.metadata.version('transformers') != '5.26.0':
    raise RuntimeError('Recheck this compatibility patch for another Transformers version.')

target = Path(importlib.metadata.distribution('transformers').locate_file('transformers/integrations/hub_kernels.py'))
content = target.read_bytes()
newline = b'\r\n' if b'\r\n' in content else b'\n'
old = newline + b'if is_kernels_available():' + newline
new = newline + b'if is_kernels_available() and _kernels_enabled():' + newline
backup = ROOT / '.cache' / 'compat' / 'hub_kernels.py.original'
if old in content:
    if content.count(old) != 1:
        raise RuntimeError('Unexpected native-kernel import guard.')
    backup.parent.mkdir(parents=True, exist_ok=True)
    if not backup.exists():
        backup.write_bytes(content)
    target.write_bytes(content.replace(old, new, 1))
elif new not in content:
    raise RuntimeError('The pinned source no longer matches this patch.')

record = {
    'transformers': '5.26.0',
    'file': target.relative_to(ROOT).as_posix(),
    'reason': 'Honor USE_HUB_KERNELS=NO before importing the optional native extension blocked by Windows.',
    'original_sha256': hashlib.sha256(backup.read_bytes()).hexdigest(),
    'patched_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
    'before': 'if is_kernels_available():',
    'after': 'if is_kernels_available() and _kernels_enabled():',
    'security_policy_changed': False,
}
(ROOT / 'results' / 'runtime_patch.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
print('Windows runtime: Hub-kernel import honors USE_HUB_KERNELS=NO; standard PyTorch remains enabled.')
