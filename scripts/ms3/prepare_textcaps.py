"""Validate Wendy's TextCaps conversion and save tentative image-level splits."""
import collections
import hashlib
import json
import random
from pathlib import Path

from glimpse_eval import prepare
from glimpse_eval.manifest import load_manifest, write_manifest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/textcaps'
OUT = DATA / 'manifests'
REPORT = ROOT / 'reports/ms3'


def save(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def split_records(records):
    """Image-grouped 90/10 split, independent of incoming record order."""
    ids = sorted(r['image_id'] for r in records)
    assert len(ids) == len(set(ids)), 'Duplicate image IDs'
    random.Random(42).shuffle(ids)
    dev_ids = set(ids[:(len(ids) + 9) // 10])
    ordered = sorted(records, key=lambda r: r['image_id'])
    dev = [r for r in ordered if r['image_id'] in dev_ids]
    train = [r for r in ordered if r['image_id'] not in dev_ids]
    smoke_ids = sorted(dev_ids, key=lambda iid: hashlib.sha256(('42:' + iid).encode()).hexdigest())[:100]
    by_id = {r['image_id']: r for r in dev}
    return dict(train=train, development=dev, smoke100=[by_id[i] for i in smoke_ids])


def main():
    validation = json.loads((REPORT / 'image_validation_full.json').read_text(encoding='utf-8'))
    assert validation['status'] == 'passed' and validation['completed'] == validation['expected']
    validated = {}
    with (ROOT / validation['identity_log']).open(encoding='utf-8') as stream:
        for line in stream:
            event = json.loads(line)
            if event['event'] == 'decoded':
                assert event['path'] not in validated
                validated[event['path']] = event['sha256']
    assert len(validated) == validation['completed']
    OUT.mkdir(parents=True, exist_ok=True)
    images = DATA / 'images'
    assert images.is_dir(), 'Extract verified images before validation/preparation'
    all_records, audit = {}, {}
    for split in ('train', 'val'):
        source = DATA / f'downloads/TextCaps_0.1_{split}.json'
        rows = json.loads(source.read_text(encoding='utf-8'))['data']
        ocr_path = DATA / f'downloads/TextVQA_Rosetta_OCR_v0.2_{split}.json'
        ocr_ids = {str(r['image_id']) for r in json.loads(ocr_path.read_text(encoding='utf-8'))['data']}
        candidates = collections.defaultdict(list)
        primary = collections.defaultdict(list)
        image_names = collections.defaultdict(set)
        primary_counts = collections.Counter()
        empty = 0
        for row in rows:
            iid = str(row['image_id'])
            primary_counts[iid] += 1
            image_names[iid].add(row['image_name'])
            if row.get('caption_str') and row['caption_str'].strip():
                primary[iid].append(row['caption_str'].strip())
            for cap in [row.get('caption_str')] + list(row.get('reference_strs') or []):
                if cap and cap.strip():
                    candidates[iid].append(cap.strip())
                else:
                    empty += 1
        assert all(len(names) == 1 for names in image_names.values()), 'Conflicting image names'
        sample_name = rows[0]['image_name'] + '.jpg'
        source_row_count = len(rows)
        # Release unused token arrays and URLs before Wendy's converter rereads JSON.
        del rows
        locations = list(images.rglob(sample_name))
        assert len(locations) == 1, locations
        image_dir = locations[0].parent
        manifest = OUT / f'official_{split}.jsonl'
        # No arbitrary five-caption truncation: preserve all unique source captions.
        cap_limit = max(len(set(c)) for c in candidates.values())
        prepare.textcaps(source, str(image_dir), manifest, ocr_json=ocr_path, max_captions=cap_limit)
        records = [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines()]
        ids = [r['image_id'] for r in records]
        assert len(ids) == len(set(ids))
        assert set(ids) == set(primary_counts), 'Dropped image IDs'
        for r in records:
            assert r['captions'] and all(c.strip() for c in r['captions'])
            assert len(r['caption_meta']) == len(r['captions'])
            assert set(r['captions']) == set(candidates[r['image_id']])
            # Reuse full decoding only for exactly the bytes recorded by the
            # fresh validator; no images or pixel arrays enter this process.
            path = Path(r['image'])
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            assert digest == validated[path.relative_to(ROOT).as_posix()], path
            # Portable paths resolve relative to the manifest, not the shell cwd.
            r['image'] = '../images/' + Path(r['image']).relative_to(images).as_posix()
        records.sort(key=lambda r: r['image_id'])
        write_manifest(records, manifest)
        ds = load_manifest(manifest)
        assert all(Path(p).is_file() for p in ds.image_paths)
        all_records[split] = records
        audit[split] = dict(source_rows=source_row_count, images=len(records), captions=ds.n_captions,
                           caption_counts=dict(collections.Counter(len(r['captions']) for r in records)),
                           source_rows_per_image=dict(collections.Counter(primary_counts.values())),
                           empty_caption_candidates=empty, dropped_image_ids=[],
                           duplicate_caption_occurrences_removed=sum(len(v)-len(set(v)) for v in candidates.values()),
                           primary_duplicate_captions=sum(len(v)-len(set(v)) for v in primary.values()),
                           deduplication_note='Candidate occurrences include caption_str plus repeated reference_strs from every row',
                           unique_captions_truncated=0, missing_ocr_image_ids=sorted(set(ids)-ocr_ids),
                           slice_sources=dict(collections.Counter(m['slice_source'] for r in records for m in r['caption_meta'])),
                           all_images_decoded=True,
                           decode_evidence='image_validation_full.json; every file SHA-256 rechecked')
        print(split, audit[split], flush=True)
    assert not ({r['image_id'] for r in all_records['train']} & {r['image_id'] for r in all_records['val']})
    subsets = split_records(all_records['train'])
    split_record = dict(status='TENTATIVE pending team meeting', seed=42,
         algorithm='sorted IDs; Python random.Random(42).shuffle; first ceil(N/10) development',
         smoke_algorithm='first 100 development IDs ordered by SHA256(42:ID)',
         **{k: [r['image_id'] for r in v] for k, v in subsets.items()},
         official_validation=[r['image_id'] for r in all_records['val']])
    split_path = REPORT / 'split_ids.json'
    if split_path.exists():
        assert json.loads(split_path.read_text(encoding='utf-8')) == split_record, 'Refusing to change existing splits'
    else:
        save(split_path, split_record)
    for name, records in subsets.items():
        write_manifest(records, OUT / f'{name}.jsonl')
    save(REPORT / 'validation.json', audit)
    save(REPORT / 'manifest_checksums.json', {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob('*.jsonl'))})


if __name__ == '__main__':
    main()
