"""Bundle validated full galleries. Hash existing bytes; never decode images."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    from glimpse_eval.manifest import load_manifest
    data = ROOT/'data'
    prior = {}
    with (ROOT/'reports/ms3/image_validation_full.jsonl').open(encoding='utf-8-sig') as stream:
        for line in stream:
            record = json.loads(line)
            if record['event'] == 'decoded':
                prior[(ROOT/record['path']).resolve()] = record['sha256']
    coco = json.loads((ROOT/'reports/ms3/2026-11-11/resumed/coco-image-checksums.json').read_text())
    prior.update({(data/'coco_karpathy5k'/path).resolve():value for path, value in coco.items()})
    definitions = {
        'textcaps-smoke100':('textcaps/manifests/smoke100.jsonl',100,500),
        'textcaps-dev':('textcaps/manifests/development.jsonl',2196,10973),
        'coco-karpathy5k':('coco_karpathy5k/coco_karpathy5k_test.jsonl',5000,25010),
    }
    files, datasets, ids = {}, {}, {}
    for name, (relative, images, captions) in definitions.items():
        manifest = data/relative
        ds = load_manifest(manifest)
        assert (ds.n_images, ds.n_captions) == (images, captions)
        assert len(set(ds.image_ids)) == images
        assert len(ds.caption_meta) == captions
        ids[name] = set(map(str, ds.image_ids))
        records = [json.loads(line) for line in manifest.read_text(encoding='utf-8-sig').splitlines()]
        for record in records:
            assert not Path(record['image']).is_absolute() and '\\' not in record['image']
            assert record['captions'] and all(c.strip() for c in record['captions'])
            if 'caption_meta' in record:
                assert len(record['caption_meta']) == len(record['captions'])
        datasets[name] = dict(manifest=relative, manifest_sha256=sha(manifest), images=images, captions=captions)
        for path in [manifest, *map(Path, ds.image_paths)]:
            path = path.resolve()
            assert path.is_relative_to(data.resolve())
            relative_path = path.relative_to(data).as_posix()
            if relative_path not in files:
                value = sha(path)
                if path != manifest.resolve():
                    assert path in prior and value == prior[path], f'Validated image identity differs: {path}'
                files[relative_path] = dict(path=relative_path, bytes=path.stat().st_size, sha256=value)
    split_path = ROOT/'reports/ms3/split_ids.json'
    splits = json.loads(split_path.read_text(encoding='utf-8-sig'))
    assert ids['textcaps-smoke100'] <= ids['textcaps-dev']
    # Membership is checked against the saved split file, never regenerated.
    dev = splits.get('development', splits.get('development_ids'))
    assert dev is not None and set(map(str, dev)) == ids['textcaps-dev']
    bundle = ROOT/'tmp/remote-handoff/full-evaluation.tar'
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle, 'w') as archive:
        for i, relative in enumerate(sorted(files)):
            archive.add(data/relative, arcname=relative, recursive=False)
            if i % 1000 == 0:
                print(f'Bundled {i}/{len(files)} files', flush=True)
        archive.add(split_path, arcname='metadata/split_ids.json', recursive=False)
    files['metadata/split_ids.json'] = dict(path='metadata/split_ids.json', bytes=split_path.stat().st_size, sha256=sha(split_path))
    # Independent streaming pass checks exact archive membership and every SHA.
    seen = set()
    with tarfile.open(bundle, 'r|') as archive:
        for member in archive:
            assert member.isfile() and member.name in files and member.name not in seen
            with archive.extractfile(member) as stream:
                assert hashlib.file_digest(stream, 'sha256').hexdigest() == files[member.name]['sha256']
            seen.add(member.name)
    assert seen == set(files)
    value = dict(datasets=datasets, files=[files[p] for p in sorted(files)],
                 bundle_local_path=bundle.relative_to(ROOT).as_posix(), bundle_bytes=bundle.stat().st_size,
                 bundle_sha256=sha(bundle), split_sha256=sha(split_path),
                 validation='All image hashes match prior successful full-decode ledgers; archive membership and SHA verified independently. No re-decoding.',
                 arrangement='Tentative seed-42 TextCaps development split; official validation excluded')
    (HERE/'full-data-inventory.json').write_text(json.dumps(value, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in value.items() if k!='files'}, indent=2))


if __name__ == '__main__':
    main()
