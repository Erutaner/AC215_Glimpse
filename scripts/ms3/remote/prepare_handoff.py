"""Prepare a small portable smoke-data bundle without modifying source data."""
import hashlib
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

def main():
    manifest = ROOT / 'data/textcaps/manifests/smoke100.jsonl'
    records = [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines()]
    assert len(records) == 100 and sum(len(r['captions']) for r in records) == 500
    expected = '7dac7d490f177322b8e60ad1dd36ca55b0bbe3c307ea4c7624d553e3c9840fd8'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == expected
    files = [manifest]
    for record in records:
        image = (manifest.parent / record['image']).resolve()
        assert image.is_relative_to((ROOT / 'data').resolve())
        files.append(image)
    inventory = []
    for path in files:
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        inventory.append(dict(path=path.relative_to(ROOT / 'data').as_posix(), bytes=path.stat().st_size, sha256=digest))
    bundle = ROOT / 'tmp/remote-handoff/textcaps-smoke100.tar'
    with tarfile.open(bundle, 'w') as archive:
        for path in files:
            archive.add(path, arcname=path.relative_to(ROOT / 'data').as_posix(), recursive=False)
    with bundle.open('rb') as stream:
        bundle_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    value = dict(manifest='textcaps/manifests/smoke100.jsonl', manifest_sha256=expected,
                 images=100, captions=500, files=inventory, bundle_sha256=bundle_sha,
                 bundle_bytes=bundle.stat().st_size, bundle_local_path=bundle.relative_to(ROOT).as_posix())
    (ROOT / 'scripts/ms3/remote/data-inventory.json').write_text(json.dumps(value, indent=2), encoding='utf-8')
    assets = json.loads((ROOT / 'reports/ms3/2026-11-11/assets.json').read_text())
    (ROOT / 'scripts/ms3/remote/pinned-assets.json').write_text(json.dumps(assets, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in value.items() if k!='files'}, indent=2))

if __name__ == '__main__':
    main()
