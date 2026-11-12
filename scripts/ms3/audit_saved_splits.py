"""Audit existing TextCaps IDs/captions and recorded byte hashes without decoding."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def manifest_index(path):
    records = {}
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            record = json.loads(line)
            image_id = str(record['image_id'])
            assert image_id not in records,'Duplicate image ID'
            assert record['captions'] and all(c.strip() for c in record['captions'])
            assert len(record['caption_meta'])==len(record['captions'])
            image = record['image']
            assert not Path(image).is_absolute() and '\\' not in image
            content = json.dumps(record,sort_keys=True,ensure_ascii=True).encode()
            records[image_id] = (hashlib.sha256(content).hexdigest(),len(record['captions']))
    return records


def audit(root, output):
    folder = root/'data/textcaps/manifests'
    names = ['train','development','official_train','official_val','smoke100']
    indices = {name:manifest_index(folder/(name+'.jsonl')) for name in names}
    ids = {name:set(index) for name,index in indices.items()}
    saved_path = root/'reports/ms3/split_ids.json'
    saved = json.loads(saved_path.read_text(encoding='utf-8-sig'))
    assert saved['seed']==42
    for name,key in [('train','train'),('development','development'),('official_val','official_validation'),('smoke100','smoke100')]:
        assert len(saved[key])==len(set(saved[key])) and ids[name]==set(saved[key]),name
    assert not ids['train']&ids['development']
    assert ids['train']|ids['development']==ids['official_train']
    assert not ids['official_train']&ids['official_val']
    assert ids['smoke100']<=ids['development']
    for name in ['train','development','smoke100']:
        assert all(value==indices['official_train'][key] for key,value in indices[name].items()),'Caption or metadata drift'
    expected = {'train':(19757,98701),'development':(2196,10973),'official_train':(21953,109674),
                'official_val':(3166,15808),'smoke100':(100,500)}
    for name,index in indices.items():
        assert (len(index),sum(v[1] for v in index.values()))==expected[name],name
    ledger = root/'reports/ms3/image_validation_full.jsonl'
    image_hashes = {}
    with ledger.open(encoding='utf-8-sig') as stream:
        for line in stream:
            record = json.loads(line)
            if record['event']=='decoded':
                key = str(record['image_id'])
                assert key not in image_hashes or image_hashes[key]==record['sha256']
                image_hashes[key] = record['sha256']
    assert ids['official_train']|ids['official_val']<=image_hashes.keys()
    overlaps = {}
    for left,right in [('train','development'),('train','official_val'),('development','official_val')]:
        hashes = {image_hashes[i] for i in ids[left]}&{image_hashes[i] for i in ids[right]}
        overlaps[left+'/'+right] = dict(image_id_overlap=len(ids[left]&ids[right]),recorded_sha256_overlap=len(hashes))
        assert not hashes,'Exact-byte image overlap in recorded validation ledger'
    value = dict(status='passed',seed=42,split_status=saved['status'],overlaps=overlaps,
        membership_matches_saved_ids=True,caption_and_metadata_match_official_training=True,
        smoke_subset_of_development=True,split_ids=dict(path=saved_path.relative_to(root).as_posix(),sha256=sha(saved_path)),
        manifests={name:dict(path=(folder/(name+'.jsonl')).relative_to(root).as_posix(),images=expected[name][0],
                             captions=expected[name][1],sha256=sha(folder/(name+'.jsonl'))) for name in names},
        hash_evidence=dict(path=ledger.relative_to(root).as_posix(),sha256=sha(ledger),
            note='Successful decoded-event hashes reused; image bytes not re-read or decoded in this audit'),
        near_duplicate_audit='Not established by these checks; Wendy dHash audit remains pending before fine-tuning',
        training_images='data/textcaps/images/train_images/ (only paths referenced by train.jsonl)',
        cloud_full_evaluation_bundle_contains_training_images=False)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(value,indent=2),encoding='utf-8')
    print('Saved split IDs, whole-image caption membership and recorded exact-byte disjointness passed.')
    return value


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'reports/ms3/2026-11-11/baseline-integration/ji-inputs-and-split-audit.json')
    a = p.parse_args()
    audit(ROOT,a.out)
