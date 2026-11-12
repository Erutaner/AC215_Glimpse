"""Package saved TextCaps splits and path-only GCS variants; never regenerate IDs."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
SHARED_IMAGES = 'gs://glimpse-512102-data/datasets/textcaps/train_images/'
COUNTS = {'train':(19757,98701),'development':(2196,10973)}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def rewrite_manifest(raw, image_prefix=SHARED_IMAGES):
    """Retain record/key/caption/meta order; replace each image field only."""
    output, ids, captions = [], [], 0
    for line in raw.decode('utf-8-sig').splitlines():
        record = json.loads(line)
        image_id = str(record['image_id'])
        filename = PurePosixPath(record['image']).name
        if filename != image_id+'.jpg':
            raise ValueError(f'Image/ID filename mismatch: {image_id}')
        if not record['captions'] or any(not c.strip() for c in record['captions']):
            raise ValueError('Empty caption')
        if len(record['caption_meta']) != len(record['captions']):
            raise ValueError('Caption metadata alignment mismatch')
        changed = dict(record)
        changed['image'] = image_prefix+filename
        output.append(json.dumps(changed,ensure_ascii=False)+'\n')
        ids.append(image_id)
        captions += len(record['captions'])
    if len(ids)!=len(set(ids)):
        raise ValueError('Duplicate image ID')
    return ''.join(output).encode('utf-8'),ids,captions


def usage():
    return '''# Ji: saved TextCaps fine-tuning inputs

This package contains the exact saved seed-42 train/development membership.
Training: 19,757 images / 98,701 captions. Development: 2,196 / 10,973.
Membership remains tentative pending team ratification; it was not regenerated.

- train.jsonl and development.jsonl are byte-for-byte copies of the local
  prepared manifests. Their image paths are relative to the manifest directory.
  Place them in data/textcaps/manifests/ next to ../images/train_images/.
- gcs/train.jsonl and gcs/development.jsonl change only image paths, pointing to
  gs://glimpse-512102-data/datasets/textcaps/train_images/. IDs, captions,
  caption_meta, record ordering and caption ordering are unchanged.
- split_ids.json is the exact saved membership/seed authority.
- CHECKSUMS.json records original and rewritten SHA-256 separately and checksums
  every other ZIP member. To verify: compare hashlib.sha256(file_bytes).hexdigest()
  against CHECKSUMS.json['files'][relative_filename].

Use train.jsonl (or its GCS variant) for fine-tuning and development.jsonl for
development evaluation. The shared original textcaps_train.jsonl includes
development images and MUST NOT be used wholesale for this fine-tuning split.
Keep each image and all its captions together. A loader using the GCS manifests
needs GCS read access and fsspec/gcsfs support (provided by glimpse-eval[models]).
glimpse-eval's manifest argument is a local JSONL path; it can read gs:// image
fields. No credentials, images or weights are included in this ZIP.

Use Wendy Wang's shared evaluator, model-specific preprocessing/tokenizers,
unchanged full development gallery and saved evaluation protocol. Keep smoke
scores separate. Official TextCaps validation remains reserved for the agreed
final evaluation. The near-duplicate audit remains pending; ID and recorded
exact-byte overlap checks passed. SigLIP is the leading baseline, with final
selection awaiting fine-tuned comparisons.

COCO 2014 Karpathy 5K is available at
gs://glimpse-512102-data/datasets/coco/karpathy5k/ with publication.json provenance
and checksums, and GCS-image manifest at
gs://glimpse-512102-data/datasets/manifests/coco_karpathy5k_test.jsonl.
All 5,000 images / 25,010 captions were preserved. Existing COCO val2017 was not
changed. The evaluation manifest remains separate from fine-tuning training data.
'''.encode('utf-8')


def package(root, destination):
    audit_path = root/'reports/ms3/2026-11-11/baseline-integration/ji-inputs-and-split-audit.json'
    audit = json.loads(audit_path.read_text(encoding='utf-8-sig'))
    if audit['status']!='passed':
        raise ValueError('Saved input audit has not passed')
    split_raw = (root/'reports/ms3/split_ids.json').read_bytes()
    if digest(split_raw)!=audit['split_ids']['sha256']:
        raise ValueError('Saved split-ID identity changed')
    saved = json.loads(split_raw)
    members = {'split_ids.json':split_raw,'README.md':usage()}
    original, rewritten, counts, membership = {}, {}, {}, {}
    original['split_ids.json'] = digest(split_raw)
    for split,expected in COUNTS.items():
        info = audit['manifests'][split]
        raw = (root/info['path']).read_bytes()
        if digest(raw)!=info['sha256']:
            raise ValueError(f'Saved {split} manifest identity changed')
        gcs,ids,captions = rewrite_manifest(raw)
        if (len(ids),captions)!=expected or (info['images'],info['captions'])!=expected:
            raise ValueError(f'{split} counts disagree with saved audit')
        if set(ids)!=set(saved[split]) or len(ids)!=len(saved[split]):
            raise ValueError(f'{split} membership differs from saved IDs')
        members[split+'.jsonl'],members['gcs/'+split+'.jsonl'] = raw,gcs
        original[split+'.jsonl'],rewritten['gcs/'+split+'.jsonl'] = digest(raw),digest(gcs)
        counts[split] = dict(images=len(ids),captions=captions)
        membership[split] = set(ids)
    if membership['train'] & membership['development']:
        raise ValueError('Train/development ID overlap')
    checksum = dict(original_sha256=original,rewritten_sha256=rewritten,
        files={name:digest(raw) for name,raw in members.items()},counts=counts,
        image_prefix=SHARED_IMAGES,seed=saved['seed'],saved_split_status=saved['status'],
        audit_sha256=digest(audit_path.read_bytes()),image_paths_only_changed=True)
    members['CHECKSUMS.json'] = json.dumps(checksum,indent=2).encode('utf-8')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(destination,'w',compression=ZIP_DEFLATED,compresslevel=9) as archive:
        for name in sorted(members):
            item = ZipInfo(name,date_time=(1980,1,1,0,0,0))
            item.compress_type = ZIP_DEFLATED
            item.external_attr = 0o100644<<16
            archive.writestr(item,members[name])
    with ZipFile(destination) as archive:
        if set(archive.namelist())!=set(members):
            raise ValueError('ZIP membership mismatch')
        for name,raw in members.items():
            if archive.read(name)!=raw:
                raise ValueError(f'ZIP bytes differ: {name}')
        for split in COUNTS:
            originals = archive.read(split+'.jsonl').decode('utf-8-sig').splitlines()
            replacements = archive.read('gcs/'+split+'.jsonl').decode('utf-8').splitlines()
            if len(originals)!=len(replacements):
                raise ValueError('Rewritten record count differs')
            for before,after in zip(originals,replacements):
                a,b = json.loads(before),json.loads(after)
                expected_image = SHARED_IMAGES+PurePosixPath(a['image']).name
                if b.pop('image')!=expected_image:
                    raise ValueError('Incorrect shared image path')
                a.pop('image')
                if a!=b:
                    raise ValueError('A non-image field changed')
    return dict(zip_path=destination.relative_to(root).as_posix() if destination.is_relative_to(root) else str(destination),
        zip_bytes=destination.stat().st_size,zip_sha256=digest(destination.read_bytes()),**checksum)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'tmp/remote-handoff/ji-textcaps-inputs.zip')
    p.add_argument('--report',type=Path,default=ROOT/'reports/ms3/2026-11-12/publication/ji-textcaps-inputs.json')
    args = p.parse_args()
    result = package(ROOT,args.out.resolve())
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({key:result[key] for key in ['zip_path','zip_bytes','zip_sha256','counts']},indent=2))
