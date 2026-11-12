"""Recorded startup override: GPU preflight, optional telemetry, smoke then full."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SOURCE_SHA = '6d45c641522057e92c4a9747374d4f37f473b13e685738aa630cefd43216ede7'
ROOT = 'gs://ac215-508622-ms3-eval/results/ms3-recovery-v1'
SMOKE = 'gs://ac215-508622-ms3-eval/inputs/0afe09d5f5d201c0-textcaps-smoke100.tar'
FULL = 'gs://ac215-508622-ms3-eval/inputs/d0423789d1d29dfa-full-evaluation.tar'

def patched_source(raw):
    assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA, 'Unexpected source bytes'
    source = raw.decode('utf-8-sig')
    start = source.index("    gpu = subprocess.run(['nvidia-smi'")
    end = source.index('    return sample', start)
    source = source[:start] + "    sample['gpu_telemetry'] = 'disabled: recovery-v1; CUDA verified separately'\n" + source[end:]
    start = source.index("    hardware = subprocess.run(['nvidia-smi'")
    end = source.index("    (args.out_dir/'hardware.txt')", start)
    source = source[:start] + '''    properties = torch.cuda.get_device_properties(0)
    hardware = json.dumps(dict(gpu=properties.name, total_memory=properties.total_memory,
        cuda=torch.version.cuda, torch=torch.__version__, telemetry='optional nvidia-smi disabled'), indent=2)
''' + source[end:]
    compile(source, 'remote_eval.py', 'exec')
    return source

def main():
    import fsspec
    run_id = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-' + str(os.getpid())
    provenance = ROOT + '/diagnostics/' + run_id
    fs, prefix = fsspec.core.url_to_fs(provenance)
    def save(name, text):
        with fs.open(prefix + '/' + name, 'w') as stream:
            stream.write(text)
    save('bootstrap.py', Path(__file__).read_text())
    target = Path('/app/remote/remote_eval.py')
    original = target.read_bytes()
    patched = patched_source(original)
    save('patch-record.json', json.dumps(dict(original_sha256=SOURCE_SHA,
        patched_sha256=hashlib.sha256(patched.encode()).hexdigest(),
        image=os.environ.get('EVAL_IMAGE_URI'), changes=['disable periodic GPU telemetry',
        'record hardware using PyTorch', 'CUDA preflight before downloads', 'smoke and full on same worker']), indent=2))
    target.write_text(patched)
    save('remote_eval.patched.py', patched)
    preflight = '''import ctypes, glob, json, os, shutil, torch
print(json.dumps(dict(torch=torch.__version__, cuda_build=torch.version.cuda,
    path=os.environ.get('PATH'), library_path=os.environ.get('LD_LIBRARY_PATH'),
    nvidia_smi=shutil.which('nvidia-smi'), gpu_devices=glob.glob('/dev/nvidia*'))), flush=True)
ctypes.CDLL('libcuda.so.1')
assert torch.cuda.is_available(), 'PyTorch cannot use CUDA'
x=torch.ones((32,32), device='cuda'); y=x@x; torch.cuda.synchronize()
assert y[0,0].item()==32
print('CUDA_PREFLIGHT_PASSED: '+torch.cuda.get_device_name(0), flush=True)
'''
    try:
        check = subprocess.run([sys.executable, '-c', preflight], capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        save('preflight.txt', 'CUDA preflight timed out after 120 seconds')
        raise
    output = check.stdout + check.stderr
    print(output, flush=True)
    save('preflight.txt', output)
    check.check_returncode()
    for phase, bundle, timeout in [('smoke', SMOKE, 3600), ('full', FULL, 14400)]:
        env = dict(os.environ, DATA_BUNDLE_URI=bundle)
        command = [sys.executable, str(target), 'run', '--phase', phase,
            '--data-root', '/data/' + phase, '--results-uri', ROOT,
            '--batch-size', '8']
        print('PHASE_START: ' + phase, flush=True)
        outcome = subprocess.run(command, env=env, timeout=timeout)
        if outcome.returncode:
            for log in sorted(Path('/results').rglob('stderr.log')):
                print(str(log) + '\n' + log.read_text()[-8000:], flush=True)
        outcome.check_returncode()
        print('PHASE_PASSED: ' + phase, flush=True)
    save('complete.json', json.dumps(dict(status='complete', smoke=True, full=True)))
    print('SMOKE_AND_FULL_COMPLETE', flush=True)

if __name__ == '__main__':
    main()

