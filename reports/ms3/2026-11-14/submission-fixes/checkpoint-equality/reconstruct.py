"""Run offline from the repository with PYTHONPATH=src/model-finetune:src/glimpse-eval/src."""
import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import tarfile
import time

p = argparse.ArgumentParser()
p.add_argument('--assets', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
args = p.parse_args()
assets, out = args.assets.resolve(), args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
expected = {
    'merged.pt': '2e5129c02e642fc92af7868624b5a140d7d5cac7054a33a74f5e5d0c76fcd7d9',
    'adapter.pt': '6ea1d912f7917322a3f310fc6b18a8b8550e607cfb01d59993368f3a1ccf8408',
    'siglip-vit-b16.tar': '722cb353d857985c251744f6eb7083aa767112db91861a18f913b1eef090f907',
}
for filename, digest in expected.items():
    h = hashlib.sha256()
    with (assets / filename).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError('Input SHA-256 mismatch: ' + filename)
os.environ['HF_HOME'] = str(out / 'huggingface')
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
hub = out / 'huggingface' / 'hub'
hub.mkdir(parents=True, exist_ok=True)
with tarfile.open(assets / 'siglip-vit-b16.tar') as archive:
    archive.extractall(hub, filter='data')

import torch
from app.evaluate import build_checkpoints
from app.train import build_model
from app.compare_checkpoints import compare

torch.set_num_threads(2)
started = time.time()
name, paths = build_checkpoints(str(assets), (1.0,), out, build_model)
report = compare(paths[1.0], assets / 'merged.pt',
                 expected_evaluated='85f26a12887649ab',
                 expected_served='2e5129c02e642fc92af7868624b5a140d7d5cac7054a33a74f5e5d0c76fcd7d9')
report['model'] = name
report['verified_at_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
report['elapsed_seconds'] = round(time.time() - started, 3)
report['peak_rss_mib'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
report['versions'] = {k:importlib.metadata.version(k) for k in
                      ('torch','torchvision','open_clip_torch','timm','transformers','safetensors')}
(out / 'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
brief={k:v for k,v in report.items() if k not in ('tensors','inputs')}
brief['inputs']=report['inputs']
brief['different_tensors']=[r for r in report['tensors'] if not r['exact_equal']]
print(json.dumps(brief,indent=2),flush=True)
raise SystemExit(0 if report['passed'] else 1)
