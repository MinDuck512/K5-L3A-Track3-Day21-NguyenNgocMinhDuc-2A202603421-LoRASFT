"""Package the existing trained adapter and a CP4-only Colab notebook."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
dest = ROOT / "out" / "colab"
dest.mkdir(parents=True, exist_ok=True)
selected = []
for directory in ("labkit", "logix", "steps", "data"):
    selected.extend(p for p in (ROOT / directory).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts and p.suffix in {".py", ".jsonl"})
selected.extend(p for p in (ROOT / "adapters/n21-lora").iterdir() if p.is_file())
selected.extend(ROOT / p for p in ("requirements.txt", "results/adapted-tool-zero.json",
                                  "results/compare.json", "results/train_validation.json"))
manifest = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(selected)}
payload = dest / "cp4_payload.zip"
with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as z:
    for name in manifest:
        z.write(ROOT / name, name)
    z.writestr("payload_manifest.json", json.dumps(manifest, indent=2))

def cell(kind, source):
    c = {"cell_type": kind, "metadata": {}, "source": source.splitlines(True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c

cells = [cell("markdown", """# LogiX — CP4 trên Colab
Tôi dùng lại adapter đã train và kết quả CP3; tôi chỉ merge, xuất GGUF f16/Q8_0/Q4_K_M rồi đánh giá cùng 30 task dev, k=3.

Chọn **Runtime → Change runtime type → T4 GPU**, rồi chạy lần lượt các ô. Ô đầu yêu cầu tải `cp4_payload.zip` cùng thư mục với notebook. Không cần cấp quyền Google Drive.
"""), cell("code", """from google.colab import files
from pathlib import Path
import os, json, hashlib, zipfile, subprocess, sys
uploaded = files.upload()
assert 'cp4_payload.zip' in uploaded, 'Hãy chọn cp4_payload.zip'
root = Path('/content/logix-cp4')
root.mkdir(exist_ok=True)
with zipfile.ZipFile('cp4_payload.zip') as z:
    assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
    z.extractall(root)
os.chdir(root)
manifest = json.loads(Path('payload_manifest.json').read_text())
for name, expected in manifest.items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
assert manifest['adapters/n21-lora/adapter_model.safetensors'] == 'f9f9c413888cda9abaa2a61e65d0abbd7c13324b30411a939b8cd272fc3189fb'
print('Payload verified:', len(manifest), 'files. No retraining.')
"""), cell("code", """import torch
assert torch.cuda.is_available(), 'Chọn T4 GPU trong Runtime → Change runtime type'
print(torch.__version__, torch.cuda.get_device_name(0))
# Keep Colab's CUDA-enabled torch; install the project dependencies.
deps = [s.strip() for s in Path('requirements.txt').read_text().splitlines()
        if s.strip() and not s.lstrip().startswith(('#', 'torch'))]
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *deps], check=True)
os.environ.update(USE_HUB_KERNELS='NO', N21_GPU_LAYERS='99', N21_CONTEXT='16384',
                  PYTHONUNBUFFERED='1', HF_HOME='/content/hf-cache')
Path('out').mkdir(exist_ok=True)
Path('results/logs').mkdir(parents=True, exist_ok=True)
subprocess.run(['nvidia-smi'], check=True)
"""), cell("code", """# Merge → convert → quantize → 3 live dev evaluations (90 trials each).
cmd = [sys.executable, '-u', 'steps/4_export.py', '--adapter', 'adapters/n21-lora', '--limit', '30', '--k', '3']
with open('results/logs/colab_cp4.log', 'w') as log:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end='')
        log.write(line)
        log.flush()
    status = proc.wait()
assert status == 0, 'CP4 failed; inspect the log above. Do not report unmeasured scores.'
r = json.loads(Path('results/export.json').read_text())
assert r['same_task_ids'] and r['template_in_gguf'] and r['template_kwargs_sent']
assert r['k'] == 3 and len(r['task_ids']) == 30 and len(r['files']) == 4
print(json.dumps(r, indent=2, ensure_ascii=False))
"""), cell("code", """# Download the measured results first. GGUF weights are separate large downloads.
import platform
evidence = {'platform': platform.platform(), 'torch': torch.__version__,
            'gpu': torch.cuda.get_device_name(0), 'payload_manifest': manifest, 'gguf': {}}
for p in Path('out').glob('*.gguf'):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    evidence['gguf'][p.name] = {'bytes': p.stat().st_size, 'sha256': h.hexdigest()}
Path('results/colab_environment.json').write_text(json.dumps(evidence, indent=2))
with zipfile.ZipFile('/content/cp4_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in Path('results').rglob('*'):
        if p.is_file(): z.write(p, p.as_posix())
files.download('/content/cp4_results.zip')
print('Results saved. Download the GGUF files below before ending this runtime.')
"""), cell("code", """# Run one at a time to preserve the exported weights locally.
files.download('/content/logix-cp4/out/n21-Q4_K_M.gguf')
# files.download('/content/logix-cp4/out/n21-Q8_0.gguf')
# files.download('/content/logix-cp4/out/n21-f16.gguf')
""")]
notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
    "colab": {"name": "LogiX_CP4_only.ipynb", "provenance": []}, "accelerator": "GPU",
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"}}, "cells": cells}
notebook_path = ROOT / 'notebooks/LogiX_CP4_only.ipynb'
notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
print(json.dumps({'payload': str(payload), 'size_mb': round(payload.stat().st_size / 1e6, 1),
                  'files': len(manifest), 'notebook': str(notebook_path)}, ensure_ascii=False))
