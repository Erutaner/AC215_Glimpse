"""Export the exact MS2 COCO parquet source to Wendy's manifest schema."""
import collections
import hashlib
import io
import json
import re
from pathlib import Path
from PIL import Image
import pyarrow.parquet as pq
from glimpse_eval.manifest import write_manifest, load_manifest
from glimpse_eval.prepare import mentions_text

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/coco_karpathy5k'
REPORT = ROOT / 'reports/ms3/2026-11-11/resumed'


def convert_row(row):
    iid = str(int(row['cocoid']))
    filename = row['filename']
    match = re.fullmatch(r'COCO_val2014_(\d{12})\.jpg', filename)
    if not match or int(match.group(1)) != int(iid):
        raise ValueError(f'Filename/official COCO ID mismatch: {iid}, {filename}')
    if row['split'] != 'test' or row['filepath'] != 'val2014':
        raise ValueError(f'Unexpected source membership: {iid}')
    caps = row['caption']
    if not caps or any(not isinstance(c, str) or not c.strip() for c in caps):
        raise ValueError(f'Empty caption: {iid}')
    sentids = row['sentids']
    if len(sentids) != len(caps) or len(row['imgid']) != len(caps):
        raise ValueError(f'Caption association length mismatch: {iid}')
    if len(set(row['imgid'])) != 1:
        raise ValueError(f'Mixed image associations: {iid}')
    if 'sentid' in row and row['sentid'] != sentids:
        raise ValueError(f'Conflicting sentence IDs: {iid}')
    return dict(image_id=iid, image=f'images/{filename}', captions=list(caps),
        caption_meta=[dict(mentions_text=mentions_text(c)[0], slice_source='heuristic',
                           source_sentid=int(s)) for c,s in zip(caps,sentids)])


def main():
    assets = json.loads((ROOT / 'reports/ms3/2026-11-11/assets.json').read_text())
    sources = sorted([x for x in assets if x['label']=='coco'],key=lambda x:x['filename'])
    assert len(sources)==2
    (OUT/'images').mkdir(parents=True,exist_ok=True)
    records=[]; ids=set(); sentence_ids=set(); checksums={}; schemas=[]
    for source in sources:
        path=ROOT/source['path']
        with path.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==source['sha256']
        parquet=pq.ParquetFile(path)
        schemas.append(str(parquet.schema_arrow))
        columns=[x for x in ['image','cocoid','filename','filepath','split','caption','sentids','sentid','imgid'] if x in parquet.schema_arrow.names]
        for batch in parquet.iter_batches(batch_size=1,columns=columns,use_threads=False):
            row=batch.to_pylist()[0]
            record=convert_row(row)
            iid=record['image_id']
            assert iid not in ids, f'Duplicate image ID: {iid}'
            ids.add(iid)
            for meta in record['caption_meta']:
                assert meta['source_sentid'] not in sentence_ids
                sentence_ids.add(meta['source_sentid'])
            raw=row['image']['bytes']
            assert raw, f'Missing embedded image: {iid}'
            target=OUT/record['image']
            digest=hashlib.sha256(raw).hexdigest()
            if target.exists():
                with target.open('rb') as f:
                    assert hashlib.file_digest(f,'sha256').hexdigest()==digest
            else:
                target.write_bytes(raw)
            print(f'Before decode {iid}',flush=True) if len(records)%500==0 else None
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
                image.close()
            checksums[record['image']]=digest
            records.append(record)
            del row,raw,batch
    assert len(records)==5000, f'Expected 5000 unique images, got {len(records)}'
    records.sort(key=lambda r:int(r['image_id']))
    manifest=OUT/'coco_karpathy5k_test.jsonl'
    write_manifest(records,manifest)
    dataset=load_manifest(manifest)
    assert dataset.n_images==5000
    for record,path in zip(records,dataset.image_paths):
        assert Path(path).resolve().is_relative_to(OUT.resolve()) and Path(path).is_file()
        assert not Path(record['image']).is_absolute() and '\\' not in record['image']
    result=dict(identity='COCO 2014 Karpathy 5K test; complete 5000-image gallery',
        source='nlphuji/mscoco_2014_5k_test_image_text_retrieval',source_ref='refs/convert/parquet',
        sources=sources,parquet_schema=schemas,images=dataset.n_images,captions=dataset.n_captions,
        caption_count_distribution=dict(collections.Counter(len(r['captions']) for r in records)),
        dropped_images=0,dropped_captions=0,readable_images=5000,batch_size=1,
        caption_associations_checked=True,portable_paths_checked=True,
        manifest=manifest.relative_to(ROOT).as_posix(),
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    (REPORT/'coco-image-checksums.json').write_text(json.dumps(checksums,indent=2))
    (REPORT/'coco-provenance.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
