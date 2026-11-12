import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('coco_adapter', Path(__file__).parents[1] / 'scripts/ms3/prepare_coco_karpathy.py')
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


def row():
    return dict(cocoid=42,filename='COCO_val2014_000000000042.jpg',split='test',
                filepath='val2014',caption=['same caption '] * 6,
                sentids=list(range(6)),sentid=list(range(6)),imgid=[7] * 6)


def test_export_preserves_all_six_captions_and_associations():
    result = adapter.convert_row(row())
    assert result['image_id'] == '42'
    assert result['image'] == 'images/COCO_val2014_000000000042.jpg'
    assert result['captions'] == ['same caption '] * 6
    assert [m['source_sentid'] for m in result['caption_meta']] == list(range(6))


@pytest.mark.parametrize('field,value', [('cocoid',43),('imgid',[1,2,1,1,1,1]),('sentids',[1]),('split','val')])
def test_export_rejects_broken_associations(field,value):
    source = row()
    source[field] = value
    with pytest.raises(ValueError):
        adapter.convert_row(source)
