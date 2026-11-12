"""Model-free tests for recovered telemetry, resume validation and imported evidence."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import fsspec
import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
REMOTE = ROOT/'scripts/ms3/remote'
HANDOFF = ROOT/'reports/ms3/2026-11-11/baseline-results'


def module(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


remote = module('integrated_remote',REMOTE/'remote_eval.py')


@pytest.fixture
def saved_attempt(tmp_path):
    source = HANDOFF/'results/full/textcaps-dev/clip-vit-b32'
    target = tmp_path/'20261112T000000Z-attempt/textcaps-dev/clip-vit-b32'
    shutil.copytree(source,target)
    return target


def reusable(target):
    return remote.reusable_results(fsspec.filesystem('file'),target.parents[2].as_posix(),'full',
        remote.inventory_config('full'),{('clip-vit-b32','textcaps-dev')},remote.assets(),
        json.loads((HANDOFF/'validation.json').read_text())['container_image'],8)


def edit(path, key, value):
    data = json.loads(path.read_text())
    data[key] = value
    path.write_text(json.dumps(data))


def test_matching_complete_attempt_can_be_reused(saved_attempt):
    assert set(reusable(saved_attempt))=={('clip-vit-b32','textcaps-dev')}


@pytest.mark.parametrize('file,key,value',[
    ('completion.json','status','failed'),('completion.json','returncode',1),
    ('runtime.json','manifest_sha256','different'),('runtime.json','model_assets',[]),
    ('runtime.json','batch_size',4),('runtime.json','precision','fp16 parameters'),
    ('runtime.json','container_image','different-image'),('runtime.json','checkpoint','fine-tuned'),
    ('runtime.json','encoder_fingerprint','wrong-activation'),
])
def test_resume_rejects_changed_configuration(saved_attempt,file,key,value):
    edit(saved_attempt/file,key,value)
    assert reusable(saved_attempt)=={}


@pytest.mark.parametrize('key,value', [('seed',0),('n_boot',999),('n_captions',10970),('ranks_file','../ranks.npz')])
def test_resume_rejects_changed_metrics_identity(saved_attempt,key,value):
    path = next(saved_attempt.glob('REMOTE-*.json'))
    edit(path,key,value)
    assert reusable(saved_attempt)=={}


@pytest.mark.parametrize('failure',['missing','corrupt','wrong-rank','missing-support'])
def test_resume_rejects_missing_or_invalid_artifacts(saved_attempt,failure):
    path = next(saved_attempt.glob('*.npz'))
    if failure=='missing': path.rename(path.with_suffix('.absent'))
    elif failure=='missing-support': (saved_attempt/'hardware.txt').rename(saved_attempt/'hardware.absent')
    elif failure=='corrupt': path.write_bytes(b'not an NPZ')
    else:
        with np.load(path,allow_pickle=False) as ranks:
            data = {k:ranks[k] for k in ranks.files}
        data['t2i'][0] = 0
        np.savez_compressed(path,**data)
    assert reusable(saved_attempt)=={}


def test_resume_first_complete_attempt_uses_time_not_score(saved_attempt):
    later = saved_attempt.parents[2]/'20261113T000000Z-attempt/textcaps-dev/clip-vit-b32'
    shutil.copytree(saved_attempt,later)
    assert next(iter(reusable(saved_attempt).values())).startswith(saved_attempt.parents[1].as_posix())


def test_optional_telemetry_missing_binary_and_timeout_do_not_abort(monkeypatch):
    monkeypatch.setenv('EVAL_GPU_TELEMETRY','nvidia-smi')
    for error in [FileNotFoundError('missing'),subprocess.TimeoutExpired('nvidia-smi',2)]:
        def failed(*args,**kwargs): raise error
        monkeypatch.setattr(remote.subprocess,'run',failed)
        assert 'gpu_telemetry' in remote.gpu_telemetry()


def test_preflight_failure_stops_before_data_or_downloads(monkeypatch):
    events = []
    def fail(): raise RuntimeError('CUDA failed')
    monkeypatch.setattr(remote,'run_cuda_preflight',fail)
    monkeypatch.setattr(remote,'stage_bundle',lambda *a:events.append('stage'))
    monkeypatch.setattr(remote,'fetch',lambda *a:events.append('fetch'))
    args = SimpleNamespace(phase='smoke',model=None,dataset=None)
    with pytest.raises(RuntimeError,match='CUDA failed'): remote.run(args)
    assert events==[]


def test_cuda_preflight_executes_tensor_check_with_fake_backend(monkeypatch,capsys):
    import ctypes
    events = []
    class Tensor:
        def __matmul__(self, other): events.append('matmul'); return self
        def __getitem__(self,key): return self
        def item(self): return 32
    def ones(shape,device):
        assert shape==(32,32) and device=='cuda'
        events.append('tensor')
        return Tensor()
    fake = SimpleNamespace(ones=ones,__version__='test',version=SimpleNamespace(cuda='12.4'),
        cuda=SimpleNamespace(is_available=lambda:True,synchronize=lambda:events.append('sync'),get_device_name=lambda n:'T4'))
    monkeypatch.setitem(sys.modules,'torch',fake)
    monkeypatch.setattr(ctypes,'CDLL',lambda name:events.append(name))
    remote.cuda_preflight()
    assert events==['libcuda.so.1','tensor','matmul','sync']
    assert 'CUDA_PREFLIGHT_PASSED' in capsys.readouterr().out


def test_completed_phase_skips_data_and_downloads_after_preflight(saved_attempt,monkeypatch):
    events = []
    fs = fsspec.filesystem('file',auto_mkdir=True)
    prefix = saved_attempt.parents[2].as_posix()
    monkeypatch.setattr(fsspec.core,'url_to_fs',lambda uri:(fs,prefix))
    monkeypatch.setenv('EVAL_IMAGE_URI',json.loads((HANDOFF/'validation.json').read_text())['container_image'])
    monkeypatch.setattr(remote,'run_cuda_preflight',lambda:events.append('preflight'))
    monkeypatch.setattr(remote,'stage_bundle',lambda *a:events.append('stage'))
    monkeypatch.setattr(remote,'fetch',lambda *a:events.append('fetch'))
    args = SimpleNamespace(phase='full',model='clip-vit-b32',dataset=['textcaps-dev'],
                           resume_completed=True,results_uri='file://test',batch_size=8)
    remote.run(args)
    assert events==['preflight']
    receipts = list(saved_attempt.parents[2].glob('resume/*/full.json'))
    assert len(receipts)==1 and len(json.loads(receipts[0].read_text())['reused'])==1


def test_pipeline_smoke_gate_and_same_worker_paths(tmp_path,monkeypatch):
    events = []
    monkeypatch.setattr(remote,'run',lambda a:events.append((a.phase,a.data_root)))
    args = SimpleNamespace(data_root=tmp_path,smoke_bundle_uri='gs://b/smoke',full_bundle_uri='gs://b/full')
    remote.pipeline(args)
    assert events==[('smoke',tmp_path/'smoke'),('full',tmp_path/'full')]
    def fail(a): raise RuntimeError('Smoke failed')
    monkeypatch.setattr(remote,'run',fail)
    with pytest.raises(RuntimeError,match='Smoke failed'): remote.pipeline(args)


def test_completion_marker_uploads_last(tmp_path,monkeypatch):
    (tmp_path/'completion.json').write_text('{}')
    (tmp_path/'runtime.json').write_text('{}')
    received = []
    fs = SimpleNamespace(put_file=lambda source,dest:received.append(Path(source).name))
    monkeypatch.setattr(fsspec.core,'url_to_fs',lambda uri:(fs,'bucket/results'))
    remote.upload_results(tmp_path,'gs://bucket/results')
    assert received[-1]=='completion.json'


def test_both_phase_payload_preserves_paths_and_pins_overlay(tmp_path):
    out = tmp_path/'job.json'
    image = json.loads((HANDOFF/'validation.json').read_text())['container_image']
    result = subprocess.run([sys.executable,str(REMOTE/'render_vertex_job.py'),
        '--image-uri',image,'--service-account','worker','--bundle-uri','gs://b/full',
        '--results-uri','gs://b/results','--phase','both','--smoke-bundle-uri','gs://b/smoke',
        '--resume-completed','--runner-uri','gs://b/remote_eval.py','--runner-sha256','a'*64,
        '--out',str(out)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    job = json.loads(out.read_text())
    assert job['scheduling']['strategy']=='SPOT' and job['scheduling']['timeout']=='18000s'
    container = job['workerPoolSpecs'][0]['containerSpec']
    assert container['command']==['/bin/sh','-c']
    shell = container['args'][0]
    assert '$PATH' in shell and '${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}' in shell
    assert 'sha256' in shell and 'pipeline' in shell and '--resume-completed' in shell


@pytest.mark.skipif(not (ROOT/'data/textcaps/manifests/development.jsonl').exists(),reason='Requires existing local manifests; no dataset download for review')
def test_imported_results_against_saved_local_manifests(tmp_path):
    verifier = module('import_verifier',REMOTE/'verify_imported_baselines.py')
    report = verifier.verify(HANDOFF,tmp_path/'verification.json')
    assert (report['full_combinations'],report['smoke_combinations'])==(8,4)


@pytest.mark.skipif(not (ROOT/'reports/ms3/image_validation_full.jsonl').exists(),reason='Requires preserved local validation ledger')
def test_actual_saved_splits_and_recorded_hash_overlap(tmp_path):
    audit = module('saved_split_audit',ROOT/'scripts/ms3/audit_saved_splits.py')
    report = audit.audit(ROOT,tmp_path/'audit.json')
    assert report['manifests']['train']['images']==19757
    assert all(v=={'image_id_overlap':0,'recorded_sha256_overlap':0} for v in report['overlaps'].values())
