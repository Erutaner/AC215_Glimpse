"""Small isolated preparation entry points. No model weights are loaded here."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'reports/ms3/2026-11-11/resumed'

def tokenizer():
    import open_clip
    tok = open_clip.get_tokenizer('ViT-B-16-SigLIP')
    texts = ['A sign reads EXIT 42.', 'A photo of a cafe.']
    ids = tok(texts)
    assert list(ids.shape) == [2, 64]
    assert ids.min().item() >= 0 and ids.max().item() < 32000
    result = dict(wrapper=type(tok).__name__, backend=type(tok.tokenizer).__name__,
                  shape=list(ids.shape), ids=ids.tolist(), texts=texts)
    (REPORT / 'siglip-tokenizer.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result))

if __name__ == '__main__':
    task = sys.argv[1]
    if task == 'tokenizer':
        tokenizer()
    elif task == 'assets':
        from fetch_preparation_assets import main
        main()
    elif task == 'coco':
        from prepare_coco_karpathy import main
        main()
