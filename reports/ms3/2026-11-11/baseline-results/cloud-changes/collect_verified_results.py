"""Collect matching completed attempts, validate ranks, export handoff artifacts."""
import concurrent.futures
import fnmatch
import hashlib
import io
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import numpy as np
from google.cloud import storage

root = Path('/home/romyli226/glimpse-ms3-spot')
out = Path('/home/romyli226/ms3-baseline-handoff-20261111')
out.mkdir(exist_ok=True)
ns = runpy.run_path(str(root/'recovery_resume_v2.py'))
patched = ns['patched_source']((root/'scripts/ms3/remote/remote_eval.py').read_bytes())
r = {'__file__':str(root/'scripts/ms3/remote/remote_eval.py'), '__name__':'inspection'}
exec(compile(patched,'remote_eval.py','exec'),r)
client = storage.Client(project='ac215-508622')
bucket = client.bucket('ac215-508622-ms3-eval')
prefix = bucket.name+'/results/ms3-recovery-v1'
blobs = {bucket.name+'/'+b.name:b for b in client.list_blobs(bucket,prefix='results/ms3-recovery-v1/')}
class FS:
    def glob(self, pattern): return [p for p in blobs if fnmatch.fnmatchcase(p,pattern)]
    def open(self,p,m):
        if p not in blobs: raise FileNotFoundError(p)
        return io.StringIO(blobs[p].download_as_text())
    def ls(self,p,detail=False): return [x for x in blobs if x.rsplit('/',1)[0]==p]
    def exists(self,p): return p in blobs
    def size(self,p): return blobs[p].size

image = json.loads((root/'resume-job-v2.json').read_text())['workerPoolSpecs'][0]['containerSpec']['imageUri']
selected = []
downloads = []
for phase in ['smoke','full']:
    wanted = set(r['selections'](phase))
    reused = r['reusable_results'](FS(),prefix,phase,r['inventory_config'](phase),wanted,r['assets'](),image,8)
    assert set(reused)==wanted, (phase,'Missing completed results',wanted-set(reused))
    for (model,dataset),marker in sorted(reused.items()):
        directory=marker.rsplit('/',1)[0]
        selected.append(dict(phase=phase,model=model,dataset=dataset,completion_uri='gs://'+marker))
        for p in FS().ls(directory):
            destination=out/'results'/phase/dataset/model/p.rsplit('/',1)[1]
            destination.parent.mkdir(parents=True,exist_ok=True)
            downloads.append((p,destination))
    print('VERIFIED_SELECTION:',phase,len(reused),flush=True)
def download(item):
    p,destination=item
    blobs[p].download_to_filename(str(destination))
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    list(pool.map(download,downloads))

alignment={}
summary=[]
for item in selected:
    phase,model,dataset=item['phase'],item['model'],item['dataset']
    folder=out/'results'/phase/dataset/model
    metrics_files=list(folder.glob('REMOTE-*.json'))
    assert len(metrics_files)==1
    metrics=json.loads(metrics_files[0].read_text())
    runtime=json.loads((folder/'runtime.json').read_text())
    completion=json.loads((folder/'completion.json').read_text())
    assert completion['status']=='complete' and completion['returncode']==0
    ni,nc=metrics['n_images'],metrics['n_captions']
    with np.load(folder/metrics['ranks_file'],allow_pickle=False) as ranks:
        assert ranks['t2i'].shape==(nc,) and ranks['i2t'].shape==(ni,)
        caption_image=ranks['caption_image']
        assert caption_image.shape==(nc,) and caption_image.min()>=0 and caption_image.max()<ni
        assert len(np.unique(caption_image))==ni
        if dataset in alignment: assert np.array_equal(alignment[dataset],caption_image)
        alignment[dataset]=caption_image.copy()
        for direction,upper in [('t2i',ni),('i2t',nc)]:
            values=ranks[direction]
            assert np.isfinite(values).all() and (values>=1).all() and (values<=upper).all()
            calculated={f'R@{k}':float((values<=k).mean()) for k in [1,5,10]}
            calculated['MRR']=float((1.0/values).mean())
            for metric,value in calculated.items():
                assert abs(metrics[direction][metric]['value']-value)<1e-10,(model,dataset,direction,metric)
            if 'medR' in metrics[direction]: assert float(np.median(values))==metrics[direction]['medR']
    assert runtime['checks']['finite_unit_embeddings'] and runtime['checks']['caption_alignment']
    summary.append(dict(**item,n_images=ni,n_captions=nc,t2i=metrics['t2i'],i2t=metrics['i2t'],
        worker_seconds=runtime['wall_seconds'],combination_seconds=completion['wall_seconds'],
        timing_s=metrics['timing_s'],manifest_sha256=runtime['manifest_sha256'],
        gpu=runtime['gpu'],architecture=runtime['architecture'],pretrained=runtime['pretrained']))
    print('RANKS_AND_METRICS_PASSED:',phase,dataset,model,flush=True)

(out/'selected-results.json').write_text(json.dumps(selected,indent=2))
(out/'verified-summary.json').write_text(json.dumps(summary,indent=2))
subprocess.run([sys.executable,str(root/'scripts/ms3/remote/export_comparison.py'),
    '--results-root',str(out/'results'),'--out-dir',str(out/'comparison')],check=True)
for name in ['recovery_bootstrap.py','recovery_resume_v2.py','remote_eval.resume-v2.py',
             'resume-job-v2.json','resume-v2-handoff.json']:
    destination=out/'cloud-changes'/name
    destination.parent.mkdir(exist_ok=True)
    shutil.copy2(root/name,destination)
shutil.copy2(__file__,out/'cloud-changes'/'collect_verified_results.py')
for name in ['pinned-assets.json','data-inventory.json','full-data-inventory.json']:
    shutil.copy2(root/'scripts/ms3/remote'/name,out/'cloud-changes'/name)
shutil.copy2('/home/romyli226/spot-eval-code.tar.gz',out/'original-evaluation-code.tar.gz')
validation=dict(status='passed',full_combinations=8,smoke_combinations=4,
    selection='Lexicographically first matching complete attempt, independent of scores',
    checks=['completion and model/data/configuration identities','required artifacts present',
    'NPZ rank shapes/ranges','caption-to-image alignment identical across models',
    'Recall@1/5/10 and MRR recalculated from ranks','median ranks checked when present'],
    limitations=['Inference and confidence intervals were not rerun during this collection',
    'Within-combination progress is not checkpointed','No final post-finetuning model selection'],
    container_image=image,source_job='5316222635367989248')
(out/'validation.json').write_text(json.dumps(validation,indent=2))
print('ALL_RESULTS_VERIFIED',flush=True)
print(json.dumps([dict(model=s['model'],dataset=s['dataset'],
    t2i=[s['t2i'][f'R@{k}']['value'] for k in [1,5,10]],
    i2t=[s['i2t'][f'R@{k}']['value'] for k in [1,5,10]],
    seconds=s['worker_seconds']) for s in summary if s['phase']=='full'],indent=2))

