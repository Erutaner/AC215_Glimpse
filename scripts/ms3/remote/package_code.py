"""Create a compact, credential-free Cloud Shell handoff and checksum inventory."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[3]


def main():
    files = []
    for base in ['scripts/ms3/remote','src/glimpse-eval/src','src/glimpse-eval/tests','tests']:
        files.extend(p for p in (ROOT/base).rglob('*') if p.is_file()
                     and '__pycache__' not in p.parts and p.suffix not in ['.pyc','.log'])
    files.extend(ROOT/p for p in ['src/glimpse-eval/pyproject.toml','src/glimpse-eval/README.md','src/glimpse-eval/ATTRIBUTION.md',
                                  'scripts/ms3/prepare_textcaps.py','scripts/ms3/prepare_coco_karpathy.py',
                                  'scripts/ms3/download.py','scripts/ms3/audit_saved_splits.py','scripts/ms3/package_ji_inputs.py'])
    for name in ['spot-plan','baseline-results','baseline-integration']:
        files.extend(p for p in (ROOT/'reports/ms3/2026-11-11'/name).rglob('*')
                     if p.is_file() and p.name!='code-bundle.json')
    files = sorted(set(files))
    bundle = ROOT/'tmp/remote-handoff/spot-eval-code.tar.gz'
    with tarfile.open(bundle,'w:gz') as archive:
        for path in files:
            archive.add(path,arcname=path.relative_to(ROOT).as_posix(),recursive=False)
    with bundle.open('rb') as stream:
        value = dict(path=bundle.relative_to(ROOT).as_posix(),bytes=bundle.stat().st_size,
                     sha256=hashlib.file_digest(stream,'sha256').hexdigest(),
                     files=[p.relative_to(ROOT).as_posix() for p in files])
    with tarfile.open(bundle) as archive:
        assert archive.getnames()==value['files']
        for path in files:
            with archive.extractfile(path.relative_to(ROOT).as_posix()) as stream, path.open('rb') as source:
                assert hashlib.file_digest(stream,'sha256').digest()==hashlib.file_digest(source,'sha256').digest()
    (ROOT/'reports/ms3/2026-11-11/spot-plan/code-bundle.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
    current = ROOT/'reports/ms3/2026-11-11/baseline-integration'
    if current.exists():
        (current/'code-bundle.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in value.items() if k!='files'},indent=2))


if __name__=='__main__':
    main()
