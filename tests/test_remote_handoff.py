import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import shlex

import pytest

ROOT = Path(__file__).parents[1]
REMOTE = ROOT / 'scripts/ms3/remote'
spec = importlib.util.spec_from_file_location('remote_eval', REMOTE / 'remote_eval.py')
remote = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote)


def test_portable_inventory_detects_changed_data(tmp_path, monkeypatch):
    (tmp_path/'example').write_bytes(b'original')
    inventory = {'files':[{'path':'example','sha256':hashlib.sha256(b'original').hexdigest()}]}
    config = tmp_path/'config'
    config.mkdir()
    (config/'data-inventory.json').write_text(json.dumps(inventory))
    monkeypatch.setattr(remote, 'HERE', config)
    assert remote.verify_data(tmp_path) == inventory
    (tmp_path/'example').write_bytes(b'changed')
    with pytest.raises(ValueError, match='identity mismatch'):
        remote.verify_data(tmp_path)


def test_smoke_bundle_preserves_manifest_and_exact_image_membership():
    inventory = json.loads((REMOTE/'data-inventory.json').read_text())
    bundle = ROOT/inventory['bundle_local_path']
    if not bundle.exists():
        pytest.skip('Local handoff bundle has not been prepared')
    assert remote.digest(bundle) == inventory['bundle_sha256']
    with tarfile.open(bundle) as archive:
        assert set(archive.getnames()) == {x['path'] for x in inventory['files']}
        for item in inventory['files']:
            with archive.extractfile(item['path']) as stream:
                assert hashlib.file_digest(stream,'sha256').hexdigest() == item['sha256']


def test_vertex_payload_uses_one_worker_and_explicit_limits(tmp_path):
    output = tmp_path/'job.json'
    subprocess.run([sys.executable,str(REMOTE/'render_vertex_job.py'),
        '--image-uri','test-image', '--machine-type','test-machine',
        '--accelerator-type','NVIDIA_TESLA_T4', '--service-account','test-account',
        '--bundle-uri','gs://test/input.tar', '--results-uri','gs://test/results',
        '--disk-gb','100', '--max-run-seconds','600', '--out',str(output)],check=True)
    job = json.loads(output.read_text())
    assert job['workerPoolSpecs'][0]['replicaCount'] == 1
    assert job['scheduling']['timeout'] == '600s'
    assert job['scheduling']['strategy'] == 'SPOT'
    assert job['scheduling']['disableRetries'] is True
    assert job['scheduling']['restartJobOnWorkerRestart'] is False
    assert job['workerPoolSpecs'][0]['machineSpec']['acceleratorCount'] == 1
    container = job['workerPoolSpecs'][0]['containerSpec']
    assert container['command']==['/bin/sh','-c']
    assert shlex.split(container['args'][0].rsplit('exec ',1)[1])[2:] == ['run','--phase','smoke','--results-uri','gs://test/results','--batch-size','8']
    assert '/usr/local/nvidia/lib64' in container['args'][0]


@pytest.mark.parametrize('version', ['v1','v2'])
def test_linux_guard_uses_container_headroom_not_commit(tmp_path, version):
    proc, cg = tmp_path/'proc', tmp_path/'cgroup'
    proc.mkdir()
    cg.mkdir()
    (proc/'meminfo').write_text('MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\nCommitted_AS: 99999999 kB\nCommitLimit: 1000 kB\n')
    assert remote.linux_memory(proc,cg)['available_bytes'] == 8*1024**3
    directory = cg if version=='v2' else cg/'memory'
    directory.mkdir(exist_ok=True)
    maximum, usage = ('memory.max','memory.current') if version=='v2' else ('memory.limit_in_bytes','memory.usage_in_bytes')
    (directory/maximum).write_text(str(4*1024**3))
    (directory/usage).write_text(str(3*1024**3+1))
    assert remote.linux_memory(proc,cg)['available_bytes'] == 1024**3-1


def test_full_plan_and_manual_selection_preserve_galleries():
    assert len(remote.selections('full')) == 8
    assert remote.selections('full',['coco-karpathy5k'],['clip-vit-l14']) == [('clip-vit-l14','coco-karpathy5k')]
    with pytest.raises(ValueError):
        remote.selections('full',['textcaps-smoke100'])
    inventory = remote.inventory_config('full')
    assert [(inventory['datasets'][d]['images'],inventory['datasets'][d]['captions']) for d in remote.DATASETS] == [(2196,10973),(5000,25010)]
    assert not any('official_val' in f['path'] for f in inventory['files'])
    assert len(inventory['files']) == 7200


def test_runner_uploads_each_combination_before_next_and_stops_on_failure(tmp_path, monkeypatch):
    from types import SimpleNamespace
    events = []
    monkeypatch.delenv('DATA_BUNDLE_URI',raising=False)
    monkeypatch.setattr(remote,'verify_data',lambda *a:None)
    monkeypatch.setattr(remote,'fetch',lambda *a:None)
    monkeypatch.setattr(remote,'linux_memory',lambda:dict(available_bytes=8*1024**3))
    monkeypatch.setattr(remote,'resource_sample',lambda pid:{})
    monkeypatch.setattr(remote,'run_cuda_preflight',lambda:None)
    class Process:
        def __init__(self, command, **kw):
            self.returncode = 0 if not events else 1
            events.append(('start',command[command.index('--dataset')+1]))
        def poll(self): return self.returncode
        def wait(self, **kw): return self.returncode
    monkeypatch.setattr(remote.subprocess,'Popen',Process)
    def upload(out, uri):
        status = json.loads((out/'completion.json').read_text())
        events.append(('upload',status['status']))
    monkeypatch.setattr(remote,'upload_results',upload)
    args = SimpleNamespace(phase='full',dataset=None,model='clip-vit-b32',data_root=tmp_path,
                           cache_root=tmp_path,out_dir=tmp_path/'out',results_uri='gs://test/results',batch_size=8)
    with pytest.raises(RuntimeError,match='exited 1'):
        remote.run(args)
    assert events == [('start','textcaps-dev'),('upload','complete'),('start','coco-karpathy5k'),('upload','failed')]


def test_exporter_separates_smoke_and_reports_missing(tmp_path):
    spec = importlib.util.spec_from_file_location('comparison',REMOTE/'export_comparison.py')
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    attempt = tmp_path/'attempt'
    attempt.mkdir()
    (attempt/'completion.json').write_text(json.dumps(dict(phase='smoke',model='clip-vit-b32',dataset='textcaps-smoke100',status='complete')))
    smoke, full = exporter.rows(tmp_path,'smoke'),exporter.rows(tmp_path,'full')
    assert len(full) == 8 and all(r['status']=='not-received' for r in full)
    assert len(smoke) == 4 and smoke[0]['status']=='incomplete-download'


def test_vertex_full_manual_rerun_keeps_spot_and_complete_dataset(tmp_path):
    output = tmp_path/'rerun.json'
    subprocess.run([sys.executable,str(REMOTE/'render_vertex_job.py'),
        '--image-uri','digest-image','--service-account','worker',
        '--bundle-uri','gs://test/full.tar','--results-uri','gs://test/results',
        '--phase','full','--model','clip-vit-l14','--dataset','coco-karpathy5k',
        '--out',str(output)],check=True)
    job = json.loads(output.read_text())
    assert job['scheduling']['strategy']=='SPOT' and job['scheduling']['timeout']=='14400s'
    pool = job['workerPoolSpecs'][0]
    assert pool['machineSpec']==dict(machineType='n1-highmem-8',acceleratorType='NVIDIA_TESLA_T4',acceleratorCount=1)
    assert shlex.split(pool['containerSpec']['args'][0].rsplit('exec ',1)[1])[-4:]==['--model','clip-vit-l14','--dataset','coco-karpathy5k']


def test_exporter_reads_metrics_ci_and_model_identity(tmp_path):
    spec = importlib.util.spec_from_file_location('comparison',REMOTE/'export_comparison.py')
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    out = tmp_path/'complete'
    out.mkdir()
    (out/'completion.json').write_text(json.dumps(dict(phase='full',model='clip-vit-b32',dataset='coco-karpathy5k',status='complete')))
    metric = {'R@1':{'value':0.5,'ci':[0.4,0.6]},'medR':2}
    result = dict(model='clip-vit-b32',n_images=5000,n_captions=25010,encoder_fingerprint='openclip',
                  dataset_fingerprint='sha256:test',seed=42,n_boot=1000,ci_method='cluster',checkpoint=None,
                  timing_s={'ranking':3},t2i=metric,i2t=metric,ranks_file='ranks.npz')
    (out/'REMOTE-BASELINE-test.json').write_text(json.dumps(result))
    (out/'ranks.npz').write_bytes(b'test presence only')
    (out/'runtime.json').write_text(json.dumps(dict(gpu='T4',architecture='ViT-B-32-quickgelu',
                                                  pretrained='openai',model_assets=[{'revision':'pinned'}],wall_seconds=10)))
    row = exporter.rows(tmp_path,'full')[0]
    assert row['t2i_R@1_ci_low']==0.4 and row['i2t_gallery']==25010
    assert row['architecture']=='ViT-B-32-quickgelu' and row['gpu']=='T4'
    result['n_captions']=25000
    (out/'REMOTE-BASELINE-test.json').write_text(json.dumps(result))
    with pytest.raises(ValueError,match='gallery identity mismatch'):
        exporter.rows(tmp_path,'full')


def test_chunked_full_gallery_matches_dense_reference_with_ties():
    import numpy as np
    from glimpse_eval.metrics import t2i_ranks,i2t_ranks
    rng = np.random.default_rng(42)
    images = rng.normal(size=(17,8)).astype(np.float32)
    texts = rng.normal(size=(86,8)).astype(np.float32)
    images[1] = images[0]
    association = np.arange(86)%17
    similarities = texts@images.T
    t2i = 1+(similarities>similarities[np.arange(86),association,None]).sum(axis=1)
    i2t = np.array([1+(similarities[association!=i,i]>similarities[association==i,i].max()).sum() for i in range(17)])
    for chunk in [1,7,2048]:
        np.testing.assert_array_equal(t2i_ranks(texts,images,association,chunk=chunk),t2i)
        np.testing.assert_array_equal(i2t_ranks(texts,images,association,chunk=chunk),i2t)
