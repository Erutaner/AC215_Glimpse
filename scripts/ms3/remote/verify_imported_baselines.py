"""Verify imported baseline artifacts against saved manifests; no model loading."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def verify(handoff, output):
    import fsspec
    import numpy as np
    from glimpse_eval.manifest import load_manifest
    spec = importlib.util.spec_from_file_location('baseline_remote',HERE/'remote_eval.py')
    remote = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(remote)
    checksums = read(handoff/'SHA256SUMS.json')
    actual_files = {p.relative_to(handoff).as_posix() for p in handoff.rglob('*') if p.is_file()}
    assert actual_files==set(checksums)|{'SHA256SUMS.json'}, 'Handoff membership changed'
    for relative, expected in checksums.items():
        target = (handoff/relative).resolve()
        assert target.is_relative_to(handoff.resolve()) and sha(target)==expected, relative
    for name in ['data-inventory.json','full-data-inventory.json','pinned-assets.json']:
        assert read(handoff/'cloud-changes'/name)==read(HERE/name),name
    # The evaluator itself is unchanged; reconcile only orchestration files.
    with tarfile.open(handoff/'original-evaluation-code.tar.gz') as archive:
        for p in (ROOT/'src/glimpse-eval/src').rglob('*.py'):
            relative = p.relative_to(ROOT).as_posix()
            with archive.extractfile(relative) as stream:
                assert hashlib.file_digest(stream,'sha256').hexdigest()==sha(p),relative
    fs = fsspec.filesystem('file')
    provenance = read(handoff/'validation.json')
    selected = read(handoff/'selected-results.json')
    image = provenance['container_image']
    records = []
    keys = set()
    for item in selected:
        phase,model,dataset = item['phase'],item['model'],item['dataset']
        key = phase,model,dataset
        assert key not in keys
        keys.add(key)
        folder = handoff/'results'/phase/dataset/model
        result,runtime,association = remote.validate_completion(fs,(folder/'completion.json').resolve().as_posix(),
            phase,remote.inventory_config(phase),remote.assets(),image,8)
        info = remote.inventory_config(phase)
        if phase=='full': info = info['datasets'][dataset]
        manifest = ROOT/'data'/info['manifest']
        assert sha(manifest)==info['manifest_sha256']
        ds = load_manifest(manifest)
        np.testing.assert_array_equal(association,ds.caption_image)
        status = read(folder/'completion.json')
        assert item['completion_uri']==status['results_uri']+'/completion.json'
        for example in read(folder/'examples.json'):
            assert example['query'] in ds.captions
            assert example['target_image_id'] in ds.image_ids
            assert len(example['top_five'])==5 and set(example['top_five'])<=set(ds.image_ids)
        records.append(dict(phase=phase,model=model,dataset=dataset,n_images=ds.n_images,n_captions=ds.n_captions,
            t2i=result['t2i'],i2t=result['i2t'],worker_seconds=runtime['wall_seconds'],
            manifest_sha256=sha(manifest),completion_uri=item['completion_uri']))
    expected = {(phase,m,d) for phase in ['smoke','full'] for m,d in remote.selections(phase)}
    assert keys==expected
    # Compare supplied comparison rows to the underlying verified result metrics.
    for phase in ['smoke','full']:
        table = read(handoff/'comparison'/f'comparison-{phase}.json')
        assert len(table)==(4 if phase=='smoke' else 8)
        assert len({(r['model'],r['dataset']) for r in table})==len(table)
        for row in table:
            record = next(r for r in records if (r['phase'],r['model'],r['dataset'])==(phase,row['model'],row['dataset']))
            assert row['status']=='complete'
            for direction in ['t2i','i2t']:
                for metric in ['R@1','R@5','R@10','MRR']:
                    assert row[f'{direction}_{metric}']==record[direction][metric]['value']
                    assert [row[f'{direction}_{metric}_ci_low'],row[f'{direction}_{metric}_ci_high']]==record[direction][metric]['ci']
    report = dict(status='passed',checksum_files=len(checksums),full_combinations=8,smoke_combinations=4,
        checks=['exact imported membership and all source SHA256','unchanged evaluator source and inventories',
                'model/weight/image/precision/seed/bootstrap/gallery/cache identities',
                'rank shapes/types/ranges and recomputed Recall/MRR/medR using Wendy metrics',
                'caption_image compared to local manifests for every model',
                'source comparison metrics/CIs compared to raw results','example membership'],
        inference_run=False,bootstrap_rerun=False,container_image=image,source_job=provenance['source_job'],records=records)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Verified eight full and four smoke combinations against local manifests; no inference.')
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--handoff-root',type=Path,default=ROOT/'reports/ms3/2026-11-11/baseline-results')
    p.add_argument('--out',type=Path,default=ROOT/'reports/ms3/2026-11-11/baseline-integration/verification.json')
    a = p.parse_args()
    verify(a.handoff_root,a.out)
