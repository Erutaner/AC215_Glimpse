"""Publication export checks; no downloads, model execution or split regeneration."""
import hashlib
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location('ji_inputs',ROOT/'scripts/ms3/package_ji_inputs.py')
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


def test_rewrite_changes_only_image_with_unicode_and_metadata_order():
    record = dict(image_id='one',image='../images/train_images/one.jpg',
                  captions=['a caf\u00e9','another caption'],caption_meta=[{'a':1,'b':2},{'b':3}],extra='preserved')
    raw = (json.dumps(record)+'\n').encode()
    result,ids,count = export.rewrite_manifest(raw)
    rewritten = json.loads(result)
    assert list(rewritten)==list(record)
    assert rewritten.pop('image')==export.SHARED_IMAGES+'one.jpg'
    record.pop('image')
    assert rewritten==record and ids==['one'] and count==2


@pytest.mark.parametrize('field,value', [('image','different.jpg'),('captions',[]),('caption_meta',[])])
def test_rewrite_rejects_invalid_associations(field,value):
    record = dict(image_id='one',image='one.jpg',captions=['caption'],caption_meta=[{}])
    record[field] = value
    with pytest.raises(ValueError): export.rewrite_manifest(json.dumps(record).encode())


@pytest.mark.skipif(not (ROOT/'data/textcaps/manifests/train.jsonl').exists(),reason='Requires existing saved local manifests')
def test_exact_saved_inputs_and_gcs_export_zip(tmp_path):
    output = tmp_path/'ji-textcaps-inputs.zip'
    report = export.package(ROOT,output)
    assert report['counts']=={'train':{'images':19757,'captions':98701},'development':{'images':2196,'captions':10973}}
    with ZipFile(output) as archive:
        assert set(archive.namelist())=={'train.jsonl','development.jsonl','gcs/train.jsonl','gcs/development.jsonl','split_ids.json','README.md','CHECKSUMS.json'}
        checks = json.loads(archive.read('CHECKSUMS.json'))
        for path,digest in checks['files'].items():
            assert hashlib.sha256(archive.read(path)).hexdigest()==digest
        for name in ['train','development']:
            original = (ROOT/'data/textcaps/manifests'/f'{name}.jsonl').read_bytes()
            assert archive.read(name+'.jsonl')==original
            assert checks['original_sha256'][name+'.jsonl']!=checks['rewritten_sha256']['gcs/'+name+'.jsonl']
        assert archive.read('split_ids.json')==(ROOT/'reports/ms3/split_ids.json').read_bytes()
    first = output.read_bytes()
    export.package(ROOT,output)
    assert output.read_bytes()==first
