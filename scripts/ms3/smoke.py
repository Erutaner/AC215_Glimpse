"""Run Wendy's evaluator unchanged; retain examples from the same embeddings."""
import hashlib
import argparse
import importlib.metadata
import json
import os
import platform
import random
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
os.environ['HF_HOME'] = str(ROOT / '.cache/huggingface')
os.environ['TORCH_HOME'] = str(ROOT / '.cache/torch')
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import numpy as np
import torch
from glimpse_eval import cli, models
from glimpse_eval.manifest import load_manifest


def main():
    from validate_images import memory as process_memory
    memory_before = process_memory()
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=list(models.REGISTRY), default='clip-vit-b32')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--out-dir', default='reports/ms3/smoke')
    args = parser.parse_args()
    os.chdir(ROOT)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    manifest = ROOT / 'data/textcaps/manifests/smoke100.jsonl'
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    ds = load_manifest(manifest)
    assert ds.n_images == 100 and ds.n_captions == 500
    captured = {}
    checks = {}
    factory = models.get_encoder

    def capture_encoder(*args, **kwargs):
        encoder = factory(*args, **kwargs)
        activations = {}
        for module in encoder.model.modules():
            label = type(module).__name__
            if 'GELU' in label:
                activations[label] = activations.get(label, 0) + 1
        expected_quick = encoder.pretrained == 'openai'
        assert bool(activations.get('QuickGELU', 0)) == expected_quick, activations
        probe = encoder.tokenizer(ds.captions[:2])
        assert probe.ndim == 2 and probe.shape[0] == 2
        embedding = getattr(encoder.model, 'token_embedding', None)
        if embedding is None:
            embedding = encoder.model.text.token_embedding
        assert 0 <= probe.min().item() <= probe.max().item() < embedding.num_embeddings
        checks.update(activations=activations, tokenizer=type(encoder.tokenizer).__name__,
                      tokenizer_shape=list(probe.shape), fingerprint=encoder.fingerprint)
        for method, key in [('encode_images', 'images'), ('encode_texts', 'texts')]:
            original = getattr(encoder, method)
            def capture(values, original=original, key=key):
                result = original(values)
                assert result.ndim == 2 and len(result) == len(values)
                assert np.isfinite(result).all()
                assert np.allclose(np.linalg.norm(result, axis=1), 1, atol=1e-4)
                captured[key] = result
                return result
            setattr(encoder, method, capture)
        return encoder

    start = time.perf_counter()
    with patch.object(cli, 'get_encoder', capture_encoder):
        result = cli.run_eval(args.model, manifest.relative_to(ROOT).as_posix(), out_dir=str(out),
                              cache_dir=None, seed=42, n_boot=1000, tag='SMOKE-' + args.model,
                              encoder_kwargs=dict(device=device, batch_size=args.batch_size, num_workers=1))
    elapsed = time.perf_counter() - start
    cli.print_result(result)
    with np.load(out / result['ranks_file']) as ranks:
        assert len(ranks['t2i']) == ds.n_captions and len(ranks['i2t']) == ds.n_images
        assert np.array_equal(ranks['caption_image'], ds.caption_image)
        assert ((ranks['t2i'] >= 1) & (ranks['t2i'] <= ds.n_images)).all()
        assert ((ranks['i2t'] >= 1) & (ranks['i2t'] <= ds.n_captions)).all()
        with (out / 'queries.jsonl').open('w', encoding='utf-8') as stream:
            for q, caption in enumerate(ds.captions):
                stream.write(json.dumps(dict(query_index=q, caption=caption,
                    image_id=ds.image_ids[ds.caption_image[q]], caption_meta=ds.caption_meta[q],
                    t2i_rank=int(ranks['t2i'][q]))) + '\n')
    examples = []
    for q in np.linspace(0, ds.n_captions - 1, 8, dtype=int):
        scores = captured['texts'][q] @ captured['images'].T
        top = np.argsort(-scores, kind='stable')[:5]
        examples.append(dict(query_index=int(q), query=ds.captions[q],
                             target_image_id=ds.image_ids[ds.caption_image[q]],
                             top_five=[dict(image_id=ds.image_ids[i], cosine=float(scores[i]),
                                            image=Path(ds.image_paths[i]).relative_to(ROOT).as_posix()) for i in top]))
    details = dict(purpose='SMOKE TEST ONLY; do not select the final model using these scores',
                   gallery_images=100, query_captions=ds.n_captions, device=device, batch_size=args.batch_size,
                   text_batch_size=args.batch_size*4, num_workers=1, cache_disabled=True,
                   python=platform.python_version(), platform=platform.platform(),
                   torch_cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                   gpu=torch.cuda.get_device_name(0) if device == 'cuda' else None,
                   total_wall_seconds=elapsed, manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                   packages={d.metadata['Name']: d.version for d in importlib.metadata.distributions()})
    weights = []
    for path in (ROOT / '.cache/huggingface/hub').glob('models--*/snapshots/*/open_clip*'):
        if path.suffix in ('.bin', '.safetensors'):
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            weights.append(dict(path=path.relative_to(ROOT).as_posix(), sha256=digest))
    details['weights'] = weights
    from glimpse_eval.cache import EmbeddingCache
    checks['cache_keys'] = {kind: EmbeddingCache.key(result['encoder_fingerprint'], result['dataset_fingerprint'], kind)
                            for kind in ('image', 'text')}
    checks['finite_unit_embeddings'] = True
    checks['caption_alignment'] = True
    checks['embedding_shapes'] = {key: list(value.shape) for key, value in captured.items()}
    checks['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated() if device == 'cuda' else None
    details['checks'] = checks
    details['process_memory_before'] = memory_before
    details['process_memory_after'] = process_memory()
    for name, value in [('examples.json', examples), ('runtime.json', details)]:
        (out / name).write_text(json.dumps(value, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
