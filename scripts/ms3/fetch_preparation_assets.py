"""Fetch the selected benchmark shards and model assets, preserving MS3 caches."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ['HF_HOME'] = str(ROOT / '.cache/huggingface')
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
from huggingface_hub import HfApi, hf_hub_download

REPORT = ROOT / 'reports/ms3/2026-11-11/assets.json'
COCO = 'nlphuji/mscoco_2014_5k_test_image_text_retrieval'
MODEL_REPOS = {
    'clip-vit-b32': 'timm/vit_base_patch32_clip_224.openai',
    'clip-vit-l14': 'timm/vit_large_patch14_clip_224.openai',
    'openclip-vit-b32-laion2b': 'laion/CLIP-ViT-B-32-laion2B-s34B-b79K',
    'siglip-vit-b16': 'timm/ViT-B-16-SigLIP',
}

def main():
    api = HfApi(token=False)
    records = []
    jobs = [('dataset', COCO, 'refs/convert/parquet', ['TEST/test/0000.parquet', 'TEST/test/0001.parquet'], 'coco')]
    for name, repo in MODEL_REPOS.items():
        names = ['open_clip_model.safetensors']
        if name == 'siglip-vit-b16':
            names += ['tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json']
        jobs.append(('model', repo, 'main', names, name))
    for kind, repo, revision, names, label in jobs:
        info = (api.dataset_info if kind == 'dataset' else api.model_info)(repo, revision=revision, files_metadata=True)
        files = {item.rfilename: item for item in info.siblings}
        for name in names:
            print(f'Fetching/reusing {label}: {name}', flush=True)
            selected = info.sha if kind == 'dataset' else revision
            path = Path(hf_hub_download(repo, name, repo_type=kind, revision=selected, token=False))
            assert info.sha in path.parts, 'Source revision changed while fetching'
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            item = files[name]
            expected = item.lfs.sha256 if item.lfs else None
            if expected and digest != expected:
                raise ValueError(f'Published SHA-256 mismatch: {repo}/{name}')
            if path.stat().st_size != item.size:
                raise ValueError(f'File size mismatch: {repo}/{name}')
            records.append(dict(label=label, repo=repo, repo_type=kind, source_ref=revision,
                revision=info.sha, filename=name, bytes=item.size, sha256=digest,
                published_sha256=expected, path=path.relative_to(ROOT).as_posix(),
                url=f'https://huggingface.co/{"datasets/" if kind == "dataset" else ""}{repo}/resolve/{info.sha}/{name}'))
            REPORT.write_text(json.dumps(records, indent=2), encoding='utf-8')
    print('All preparation assets verified.', flush=True)

if __name__ == '__main__':
    main()
