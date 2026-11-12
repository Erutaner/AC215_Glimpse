"""Sequential baseline orchestration with opt-in reuse of verified complete results."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from pathlib import PurePosixPath
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
MODELS = ['clip-vit-b32', 'clip-vit-l14', 'openclip-vit-b32-laion2b', 'siglip-vit-b16']
DATASETS = ['textcaps-dev', 'coco-karpathy5k']
PRECISION = 'fp32 parameters; CUDA fp16 autocast; fp32 normalized embeddings'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inventory_config(phase):
    name = 'full-data-inventory.json' if phase == 'full' else 'data-inventory.json'
    return json.loads((HERE/name).read_text(encoding='utf-8-sig'))


def selections(phase, datasets=None, models=None):
    allowed = DATASETS if phase == 'full' else ['textcaps-smoke100']
    selected = datasets or allowed
    if any(d not in allowed for d in selected):
        raise ValueError(f'{phase} requires datasets from {allowed}')
    return [(m, d) for m in (models or MODELS) for d in selected]


def verify_data(root, phase='smoke'):
    inventory = inventory_config(phase)
    for item in inventory['files']:
        path = (root/item['path']).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != item['sha256']:
            raise ValueError(f'Data identity mismatch: {item["path"]}')
    return inventory


def configure(cache, offline):
    os.environ['HF_HOME'] = str(cache)
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['HF_HUB_OFFLINE'] = '1' if offline else '0'


def assets():
    return json.loads((HERE/'pinned-assets.json').read_text(encoding='utf-8-sig'))


def fetch(cache, selected_models=None):
    configure(cache, False)
    from huggingface_hub import hf_hub_download
    for item in assets():
        if item['repo_type'] != 'model' or (selected_models and item['label'] not in selected_models):
            continue
        path = Path(hf_hub_download(item['repo'], item['filename'], revision=item['revision'], token=False))
        if digest(path) != item['sha256']:
            raise ValueError(f'Asset checksum mismatch: {item["repo"]}/{item["filename"]}')
        ref = cache/'hub'/('models--'+item['repo'].replace('/', '--'))/'refs/main'
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(item['revision'])
        print(f'Verified {item["label"]}/{item["filename"]}', flush=True)


def stage_bundle(root, uri, phase='smoke'):
    import shutil
    import tarfile
    import fsspec
    root.mkdir(parents=True, exist_ok=True)
    archive_path = root/'input-data.tar'
    with fsspec.open(uri, 'rb') as source, archive_path.open('wb') as dest:
        shutil.copyfileobj(source, dest, 1024*1024)
    if digest(archive_path) != inventory_config(phase)['bundle_sha256']:
        raise ValueError('Data bundle SHA-256 mismatch')
    with tarfile.open(archive_path) as archive:
        for member in archive.getmembers():
            target = (root/member.name).resolve()
            if not target.is_relative_to(root.resolve()) or not (member.isfile() or member.isdir()):
                raise ValueError('Unsafe archive entry')
        archive.extractall(root, filter='data')


def linux_memory(proc=Path('/proc'), cgroup=Path('/sys/fs/cgroup')):
    """Host MemAvailable bounded by cgroup v2/v1 headroom, not Linux commit."""
    fields = {}
    for line in (proc/'meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        fields[key] = int(value.strip().split()[0])*1024
    limits = []
    paths = [cgroup, cgroup/'memory']
    membership = proc/'self/cgroup'
    if membership.exists():
        for line in membership.read_text().splitlines():
            _, controllers, relative = line.split(':', 2)
            if not controllers or 'memory' in controllers.split(','):
                base = cgroup if not controllers else cgroup/'memory'
                current = base/relative.lstrip('/')
                if current.is_relative_to(base):
                    paths.extend([current, *[p for p in current.parents if p.is_relative_to(base)]])
    for directory in set(paths):
        for maximum, usage in [('memory.max','memory.current'), ('memory.limit_in_bytes','memory.usage_in_bytes')]:
            try:
                raw = (directory/maximum).read_text().strip()
                if raw != 'max':
                    limit, used = int(raw), int((directory/usage).read_text())
                    if limit < fields['MemTotal']:
                        limits.append((limit, used))
            except FileNotFoundError:
                pass
    return dict(available_bytes=min([fields['MemAvailable']]+[max(0, limit-used) for limit, used in limits]),
                host_available_bytes=fields['MemAvailable'], host_total_bytes=fields['MemTotal'],
                cgroup_limits=sorted(limits))


def gpu_telemetry():
    """Telemetry is optional; CUDA correctness is verified by the preflight."""
    if os.environ.get('EVAL_GPU_TELEMETRY') != 'nvidia-smi':
        return {'gpu_telemetry':'disabled; CUDA checked separately'}
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=2)
        if gpu.returncode == 0:
            return {'gpu_mib_and_utilization_percent':gpu.stdout.strip()}
        return {'gpu_telemetry':f'nvidia-smi exited {gpu.returncode}'}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'gpu_telemetry':type(error).__name__}


def cuda_preflight():
    """Real tensor operation in a short child process, before asset downloads."""
    import ctypes
    import torch
    ctypes.CDLL('libcuda.so.1')
    if not torch.cuda.is_available():
        raise RuntimeError('PyTorch cannot use CUDA')
    x = torch.ones((32,32),device='cuda')
    y = x@x
    torch.cuda.synchronize()
    assert y[0,0].item()==32
    print(json.dumps(dict(status='CUDA_PREFLIGHT_PASSED',gpu=torch.cuda.get_device_name(0),
                          torch=torch.__version__,cuda=torch.version.cuda)),flush=True)


def run_cuda_preflight():
    subprocess.run([sys.executable,str(Path(__file__).resolve()),'preflight'],check=True,timeout=120)


def resource_sample(pid):
    sample = {}
    try:
        status = Path(f'/proc/{pid}/status').read_text().splitlines()
        sample['worker_memory_bytes'] = {line.split(':')[0]:int(line.split()[1])*1024
            for line in status if line.startswith(('VmRSS:', 'VmHWM:', 'VmSize:'))}
    except FileNotFoundError:
        pass
    sample.update(gpu_telemetry())
    return sample


def worker(args):
    configure(args.cache_root, True)
    inventory = inventory_config(args.phase)
    if not args.parent_verified:
        verify_data(args.data_root, args.phase)
    info = inventory['datasets'][args.dataset[0]] if args.phase == 'full' else inventory
    for item in assets():
        if item['label'] == args.model:
            path = args.cache_root/'hub'/('models--'+item['repo'].replace('/', '--'))/'snapshots'/item['revision']/item['filename']
            if digest(path) != item['sha256']:
                raise ValueError('Cached model/tokenizer bytes differ from pinned source')
    import importlib.metadata as metadata
    import resource
    from unittest.mock import patch
    import numpy as np
    import torch
    from glimpse_eval import cli, models
    from glimpse_eval.cache import EmbeddingCache
    from glimpse_eval.manifest import load_manifest
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise RuntimeError('CUDA-capable PyTorch and a visible GPU are required')
    torch.manual_seed(42)
    np.random.seed(42)
    torch.use_deterministic_algorithms(True)
    manifest = args.data_root/info['manifest']
    dataset = load_manifest(manifest)
    assert (dataset.n_images, dataset.n_captions) == (info['images'], info['captions'])
    captured, checks = {}, {}

    def encoder_factory(*a, **kw):
        encoder = models.get_encoder(*a, **kw)
        activations = {}
        for module in encoder.model.modules():
            name = type(module).__name__
            if 'GELU' in name:
                activations[name] = activations.get(name, 0)+1
        assert bool(activations.get('QuickGELU')) == (encoder.pretrained == 'openai')
        tokens = encoder.tokenizer(dataset.captions[:2])
        assert tokens.ndim == 2 and tokens.shape[0] == 2
        checks.update(activations=activations, tokenizer=type(encoder.tokenizer).__name__, token_shape=list(tokens.shape))
        checks['parameter_dtype'] = str(next(encoder.model.parameters()).dtype)
        checks['parameter_device'] = str(next(encoder.model.parameters()).device)
        assert checks['parameter_dtype'] == 'torch.float32'
        assert checks['parameter_device'].startswith('cuda')
        for method, kind in [('encode_images','images'), ('encode_texts','texts')]:
            original = getattr(encoder, method)
            def encode(values, original=original, kind=kind):
                array = original(values)
                assert len(array) == len(values) and np.isfinite(array).all()
                assert np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-4)
                captured[kind] = array
                return array
            setattr(encoder, method, encode)
        return encoder

    args.out_dir.mkdir(parents=True, exist_ok=True)
    properties = torch.cuda.get_device_properties(0)
    hardware = json.dumps(dict(gpu=properties.name,total_memory=properties.total_memory,
        cuda=torch.version.cuda,torch=torch.__version__,telemetry=gpu_telemetry()),indent=2)
    (args.out_dir/'hardware.txt').write_text(hardware)
    start = time.monotonic()
    with patch.object(cli, 'get_encoder', encoder_factory):
        result = cli.run_eval(args.model, str(manifest), out_dir=str(args.out_dir), cache_dir=None,
            seed=42, n_boot=1000, tag=('REMOTE-SMOKE-' if args.phase=='smoke' else 'REMOTE-BASELINE-')+args.model,
            encoder_kwargs=dict(device='cuda', batch_size=args.batch_size, num_workers=1))
    with np.load(args.out_dir/result['ranks_file']) as ranks:
        assert np.array_equal(ranks['caption_image'], dataset.caption_image)
        assert ranks['t2i'].shape == (dataset.n_captions,) and ranks['i2t'].shape == (dataset.n_images,)
        assert ((ranks['t2i']>=1) & (ranks['t2i']<=dataset.n_images)).all()
        assert ((ranks['i2t']>=1) & (ranks['i2t']<=dataset.n_captions)).all()
    assert result['cache'] == {'image_hit':False, 'text_hit':False}
    assert result['dataset_fingerprint'] == 'sha256:'+info['manifest_sha256'][:32]
    checks['cache_keys'] = {k:EmbeddingCache.key(result['encoder_fingerprint'], result['dataset_fingerprint'], k) for k in ['image','text']}
    checks.update(finite_unit_embeddings=True, caption_alignment=True)
    examples = []
    for q in np.linspace(0, dataset.n_captions-1, 8, dtype=int):
        top = np.argsort(-(captured['texts'][q] @ captured['images'].T), kind='stable')[:5]
        examples.append(dict(query=dataset.captions[q], target_image_id=dataset.image_ids[dataset.caption_image[q]],
                             top_five=[dataset.image_ids[i] for i in top]))
    runtime = dict(purpose='environment smoke test; not model-selection evidence' if args.phase=='smoke' else 'full baseline evaluation',
        checks=checks, wall_seconds=time.monotonic()-start, gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_host_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        packages={d.metadata['Name']:d.version for d in metadata.distributions()},
        phase=args.phase, dataset_key=args.dataset[0], machine_type=os.environ.get('EVAL_MACHINE_TYPE'),
        architecture=models.REGISTRY[args.model][0], pretrained=models.REGISTRY[args.model][1], checkpoint='base',
        container_image=os.environ.get('EVAL_IMAGE_URI'), batch_size=args.batch_size,
        precision=PRECISION, runner_sha256=digest(Path(__file__)),
        model_assets=[x for x in assets() if x['label']==args.model],
        encoder_fingerprint=result['encoder_fingerprint'], manifest_sha256=info['manifest_sha256'])
    (args.out_dir/'runtime.json').write_text(json.dumps(runtime, indent=2))
    (args.out_dir/'examples.json').write_text(json.dumps(examples, indent=2))
    cli.print_result(result)


def upload_results(out, uri):
    import fsspec
    fs, prefix = fsspec.core.url_to_fs(uri)
    # Completion marker last: interrupted uploads must never look complete.
    files = sorted((p for p in out.rglob('*') if p.is_file()), key=lambda p:p.name=='completion.json')
    for path in files:
        fs.put_file(str(path), prefix.rstrip('/')+'/'+path.relative_to(out).as_posix())


def validate_completion(fs, marker, phase, inventory, model_assets, image, batch_size):
    """Validate saved configuration and ranks without inference or bootstrap reruns."""
    import io
    import numpy as np
    from glimpse_eval import metrics as retrieval
    from glimpse_eval.models import REGISTRY
    from glimpse_eval.cache import EmbeddingCache
    def read(path):
        with fs.open(path,'r') as stream:
            return json.load(stream)
    def require(condition, message):
        if not condition:
            raise ValueError(message)
    status = read(marker)
    require(isinstance(status,dict),'Invalid completion metadata')
    model,dataset = status['model'],status['dataset']
    require((model,dataset) in selections(phase),'Unexpected model/dataset')
    require(status['phase']==phase and status['status']=='complete' and status['returncode']==0,'Incomplete attempt')
    info = inventory['datasets'][dataset] if phase=='full' else inventory
    base = marker.rsplit('/',1)[0]
    runtime = read(base+'/runtime.json')
    require(isinstance(runtime,dict),'Invalid runtime metadata')
    arch,pretrained = REGISTRY[model]
    fingerprint = f'open_clip:{arch}:{pretrained}:base:v2.29.0'
    expected = dict(phase=phase,dataset_key=dataset,container_image=image,batch_size=batch_size,
        manifest_sha256=info['manifest_sha256'],checkpoint='base',precision=PRECISION,
        machine_type='n1-highmem-8',gpu='Tesla T4',architecture=arch,pretrained=pretrained,
        encoder_fingerprint=fingerprint,model_assets=[a for a in model_assets if a['label']==model])
    require(all(runtime.get(k)==v for k,v in expected.items()),'Runtime identity mismatch')
    checks = runtime['checks']
    require(checks.get('finite_unit_embeddings') and checks.get('caption_alignment'),'Embedding/alignment checks missing')
    require(checks.get('parameter_dtype')=='torch.float32' and checks.get('parameter_device','').startswith('cuda'),'Precision/device mismatch')
    require(bool(checks.get('activations',{}).get('QuickGELU')) == (pretrained=='openai'),'Activation mismatch')
    files = fs.ls(base,detail=False)
    require(all(base+'/'+name in files for name in ['hardware.txt','examples.json','stdout.log','stderr.log','memory.jsonl']), 'Missing supporting artifact')
    candidates = [p for p in files if PurePosixPath(p).name.startswith('REMOTE-') and p.endswith('.json')]
    require(len(candidates)==1,'Expected one metric artifact')
    result = read(candidates[0])
    require(isinstance(result,dict),'Invalid metric metadata')
    expected_metrics = dict(model=model,seed=42,n_boot=1000,n_images=info['images'],n_captions=info['captions'],
        checkpoint=None,dataset_fingerprint='sha256:'+info['manifest_sha256'][:32],encoder_fingerprint=fingerprint,
        cache={'image_hit':False,'text_hit':False})
    require(all(result.get(k)==v for k,v in expected_metrics.items()),'Metric identity mismatch')
    require(checks.get('cache_keys')=={k:EmbeddingCache.key(fingerprint,result['dataset_fingerprint'],k) for k in ['image','text']},'Cache fingerprint mismatch')
    rank = result['ranks_file']
    require(bool(rank) and PurePosixPath(rank).name==rank and '\\' not in rank,'Unsafe rank artifact path')
    with fs.open(base+'/'+rank,'rb') as stream:
        raw = stream.read()
    with np.load(io.BytesIO(raw),allow_pickle=False) as ranks:
        association = ranks['caption_image'].copy()
        ni,nc = info['images'],info['captions']
        require(association.shape==(nc,) and np.issubdtype(association.dtype,np.integer),'Invalid caption associations')
        require(association.min()>=0 and association.max()<ni and len(np.unique(association))==ni,'Incomplete caption associations')
        for direction,size,upper in [('t2i',nc,ni),('i2t',ni,nc)]:
            values = ranks[direction]
            require(values.shape==(size,) and np.issubdtype(values.dtype,np.integer),'Invalid rank shape/type')
            require(np.isfinite(values).all() and (values>=1).all() and (values<=upper).all(),'Rank outside gallery')
            calculated = retrieval.summarize(values)
            for metric in ['R@1','R@5','R@10','MRR']:
                saved = result[direction][metric]
                require(abs(calculated[metric]-saved['value'])<1e-10,'Ranks/metrics disagree')
                lo,hi = saved['ci']
                require(np.isfinite([lo,hi]).all() and 0<=lo<=hi<=1,'Invalid saved confidence interval')
            require(calculated['medR']==result[direction]['medR'] and result[direction]['n']==size,'Rank summary mismatch')
    return result,runtime,association


def reusable_results(fs,prefix,phase,inventory,wanted,model_assets,image,batch_size):
    """First valid complete attempt by path order; never choose by score."""
    import zipfile
    if not image or '@sha256:' not in image:
        raise ValueError('Resume requires an immutable container image digest')
    chosen = {}
    for marker in sorted(fs.glob(prefix.rstrip('/')+'/*/*/*/completion.json')):
        try:
            with fs.open(marker,'r') as stream:
                status = json.load(stream)
            if not isinstance(status,dict):
                continue
            key = status.get('model'),status.get('dataset')
            if key not in wanted or key in chosen:
                continue
            validate_completion(fs,marker,phase,inventory,model_assets,image,batch_size)
            chosen[key] = marker
        except (FileNotFoundError,ValueError,KeyError,TypeError,EOFError,zipfile.BadZipFile):
            continue
    return chosen


def run(args):
    combinations = selections(args.phase, args.dataset, [args.model] if args.model else None)
    run_cuda_preflight()
    if getattr(args,'resume_completed',False):
        if not args.results_uri:
            raise ValueError('--resume-completed requires --results-uri')
        import fsspec
        fs,prefix = fsspec.core.url_to_fs(args.results_uri)
        completed = reusable_results(fs,prefix,args.phase,inventory_config(args.phase),
            set(combinations),assets(),os.environ.get('EVAL_IMAGE_URI'),args.batch_size)
        receipt = dict(phase=args.phase,reused=[dict(model=m,dataset=d,completion_uri=fs.unstrip_protocol(p))
            for (m,d),p in completed.items()])
        with fs.open(prefix.rstrip('/')+'/resume/'+uuid.uuid4().hex+'/'+args.phase+'.json','w') as stream:
            json.dump(receipt,stream,indent=2)
        print(json.dumps(receipt),flush=True)
        combinations = [key for key in combinations if key not in completed]
        if not combinations:
            return
    if os.environ.get('DATA_BUNDLE_URI'):
        stage_bundle(args.data_root, os.environ['DATA_BUNDLE_URI'], args.phase)
    verify_data(args.data_root, args.phase)
    fetch(args.cache_root, {m for m, _ in combinations})
    attempt = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())+'-'+uuid.uuid4().hex[:12]
    for model, dataset in combinations:
        out = args.out_dir/attempt/dataset/model
        out.mkdir(parents=True)
        uri = f'{args.results_uri.rstrip("/")}/{attempt}/{dataset}/{model}' if args.results_uri else None
        status = dict(status='failed', phase=args.phase, model=model, dataset=dataset,
                      attempt=attempt, results_uri=uri, started_at=time.time(), batch_size=args.batch_size)
        process = None
        try:
            command = [sys.executable, str(Path(__file__).resolve()), 'worker', '--model', model,
                '--phase', args.phase, '--dataset', dataset, '--parent-verified',
                '--data-root', str(args.data_root), '--cache-root', str(args.cache_root),
                '--out-dir', str(out), '--batch-size', str(args.batch_size)]
            if linux_memory()['available_bytes'] < 1024**3:
                raise RuntimeError('Less than 1 GiB available before worker start')
            print(f'Starting {dataset}/{model}; results destination {uri}', flush=True)
            with (out/'stdout.log').open('w') as stdout, (out/'stderr.log').open('w') as stderr:
                process = subprocess.Popen(command, stdout=stdout, stderr=stderr)
                try:
                    with (out/'memory.jsonl').open('w') as log:
                        last_diagnostic = 0
                        while process.poll() is None:
                            sample = dict(time=time.time(), **linux_memory())
                            if sample['time']-last_diagnostic >= 5:
                                sample.update(resource_sample(process.pid))
                                last_diagnostic = sample['time']
                                print(json.dumps(dict(model=model,dataset=dataset,**sample)),flush=True)
                            log.write(json.dumps(sample)+'\n')
                            log.flush()
                            if sample['available_bytes'] < 1024**3:
                                raise RuntimeError(f'System-memory limit reached for {model}')
                            time.sleep(0.25)
                finally:
                    if process.poll() is None:
                        process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                if process.returncode:
                    raise RuntimeError(f'{model} exited {process.returncode}; inspect stderr.log')
            status['status'] = 'complete'
        except BaseException as error:
            status['error'] = str(error)
            raise
        finally:
            status.update(finished_at=time.time(), returncode=process.returncode if process else None)
            status['wall_seconds'] = status['finished_at']-status['started_at']
            (out/'completion.json').write_text(json.dumps(status, indent=2))
            if uri:
                upload_results(out, uri)
            print(json.dumps(status), flush=True)


def pipeline(args):
    """Smoke gate followed by full evaluation on the same allocated worker."""
    previous = os.environ.get('DATA_BUNDLE_URI')
    try:
        for phase,bundle in [('smoke',args.smoke_bundle_uri),('full',args.full_bundle_uri)]:
            child = argparse.Namespace(**vars(args))
            child.phase,child.data_root = phase,args.data_root/phase
            os.environ['DATA_BUNDLE_URI'] = bundle
            print('PHASE_START: '+phase,flush=True)
            run(child)
            print('PHASE_PASSED: '+phase,flush=True)
    finally:
        if previous is None:
            os.environ.pop('DATA_BUNDLE_URI',None)
        else:
            os.environ['DATA_BUNDLE_URI'] = previous


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['plan','fetch','run','worker','preflight','pipeline'])
    p.add_argument('--resume-completed',action='store_true')
    p.add_argument('--smoke-bundle-uri')
    p.add_argument('--full-bundle-uri')
    p.add_argument('--model', choices=MODELS)
    p.add_argument('--phase', choices=['smoke','full'], default='smoke')
    p.add_argument('--dataset', action='append', choices=DATASETS+['textcaps-smoke100'])
    p.add_argument('--parent-verified', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--data-root', type=Path, default=Path('/data'))
    p.add_argument('--cache-root', type=Path, default=Path('/cache/huggingface'))
    p.add_argument('--out-dir', type=Path, default=Path('/results'))
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--results-uri')
    args = p.parse_args()
    if args.batch_size < 1:
        p.error('batch size must be positive')
    if args.action == 'plan':
        print(json.dumps(dict(combinations=selections(args.phase,args.dataset,[args.model] if args.model else None),
            batch_size=args.batch_size, loader_workers=1, bundle_sha256=inventory_config(args.phase)['bundle_sha256'],
            separate_processes=True, cache_disabled=True), indent=2))
    elif args.action == 'preflight':
        cuda_preflight()
    elif args.action == 'pipeline':
        if not args.smoke_bundle_uri or not args.full_bundle_uri or args.dataset or args.model:
            p.error('pipeline requires both bundle URIs and runs all models/datasets')
        pipeline(args)
    elif args.action == 'fetch':
        fetch(args.cache_root, [args.model] if args.model else None)
    elif args.action == 'worker':
        if not args.model or not args.dataset or len(args.dataset)!=1:
            p.error('worker requires --model and exactly one --dataset')
        selections(args.phase,args.dataset,[args.model])
        worker(args)
    else:
        run(args)

if __name__ == '__main__':
    main()
