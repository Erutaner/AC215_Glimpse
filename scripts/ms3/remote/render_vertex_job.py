"""Render a one-T4 Spot job; optional pinned runner overlay avoids an image rebuild."""
import argparse
import json
from pathlib import Path
import re
import shlex

VERIFIED_IMAGE = 'us-central1-docker.pkg.dev/ac215-508622/ms3-eval/evaluator@sha256:b50cf09e03def9ab1212cb084283b0eb280e6de012da75ad04127ec4a9a7a990'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--image-uri',required=True,help='Built sha256 digest, not mutable tag')
    p.add_argument('--machine-type',default='n1-highmem-8')
    p.add_argument('--accelerator-type',choices=['NVIDIA_TESLA_T4'],default='NVIDIA_TESLA_T4')
    p.add_argument('--service-account',required=True)
    p.add_argument('--bundle-uri',required=True,help='Full bundle when phase=both')
    p.add_argument('--smoke-bundle-uri')
    p.add_argument('--results-uri',required=True)
    p.add_argument('--phase',choices=['smoke','full','both'],default='smoke')
    p.add_argument('--model',choices=['clip-vit-b32','clip-vit-l14','openclip-vit-b32-laion2b','siglip-vit-b16'])
    p.add_argument('--dataset',choices=['textcaps-smoke100','textcaps-dev','coco-karpathy5k'])
    p.add_argument('--resume-completed',action='store_true')
    p.add_argument('--runner-uri',help='Reviewed remote_eval.py object; worker must have read access')
    p.add_argument('--runner-sha256',help='Required with --runner-uri')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--disk-gb',type=int,default=100)
    p.add_argument('--max-run-seconds',type=int)
    p.add_argument('--out',required=True,type=Path)
    a = p.parse_args()
    if not a.bundle_uri.startswith('gs://') or not a.results_uri.startswith('gs://'):
        p.error('Bundle and results URIs must be explicit GCS destinations')
    if bool(a.runner_uri)!=bool(a.runner_sha256) or (a.runner_uri and
        (not a.runner_uri.startswith('gs://') or not re.fullmatch('[a-f0-9]{64}',a.runner_sha256))):
        p.error('Runner overlay requires GCS URI and exact SHA-256')
    if a.image_uri==VERIFIED_IMAGE and not a.runner_uri:
        p.error('Verified image predates integrated fixes: supply a reviewed runner overlay and SHA-256')
    if a.phase=='both' and (not a.smoke_bundle_uri or not a.smoke_bundle_uri.startswith('gs://') or a.dataset or a.model):
        p.error('phase=both requires --smoke-bundle-uri and runs every candidate')
    if a.dataset and ((a.phase=='smoke')!=(a.dataset=='textcaps-smoke100')):
        p.error('Dataset does not belong to chosen phase')
    seconds = a.max_run_seconds if a.max_run_seconds is not None else {'smoke':3600,'full':14400,'both':18000}[a.phase]
    if min(a.disk_gb,seconds,a.batch_size)<=0:
        p.error('Disk, batch size and runtime must be positive')
    args = ['pipeline'] if a.phase=='both' else ['run','--phase',a.phase]
    args += ['--results-uri',a.results_uri,'--batch-size',str(a.batch_size)]
    if a.phase=='both':
        args += ['--smoke-bundle-uri',a.smoke_bundle_uri,'--full-bundle-uri',a.bundle_uri]
    for key in ['model','dataset']:
        if getattr(a,key): args += ['--'+key,getattr(a,key)]
    if a.resume_completed: args.append('--resume-completed')
    # Preserve inherited container paths, including /opt/venv/bin; no login shell.
    shell = 'export PATH="/usr/local/nvidia/bin:/usr/local/cuda/bin:$PATH"; '
    shell += 'export LD_LIBRARY_PATH="/usr/local/nvidia/lib64:/usr/local/nvidia/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; '
    if a.runner_uri:
        overlay = ('import hashlib,sys; from pathlib import Path; import fsspec; '
                   "stream=fsspec.open(sys.argv[1],'rb').open(); raw=stream.read(); stream.close(); "
                   "assert hashlib.sha256(raw).hexdigest()==sys.argv[2], 'Runner SHA-256 mismatch'; "
                   "compile(raw,'remote_eval.py','exec'); Path('/app/remote/remote_eval.py').write_bytes(raw)")
        shell += shlex.join(['python','-c',overlay,a.runner_uri,a.runner_sha256])+' && '
    shell += 'exec '+shlex.join(['python','/app/remote/remote_eval.py',*args])
    job = dict(serviceAccount=a.service_account,
        scheduling=dict(strategy='SPOT',timeout=f'{seconds}s',restartJobOnWorkerRestart=False,disableRetries=True),
        workerPoolSpecs=[dict(replicaCount=1,
            machineSpec=dict(machineType=a.machine_type,acceleratorType=a.accelerator_type,acceleratorCount=1),
            diskSpec=dict(bootDiskType='pd-ssd',bootDiskSizeGb=a.disk_gb),
            containerSpec=dict(imageUri=a.image_uri,command=['/bin/sh','-c'],args=[shell],env=[
                dict(name='DATA_BUNDLE_URI',value=a.bundle_uri),dict(name='EVAL_MACHINE_TYPE',value=a.machine_type),
                dict(name='EVAL_IMAGE_URI',value=a.image_uri),dict(name='OMP_NUM_THREADS',value='8'),
                dict(name='OPENBLAS_NUM_THREADS',value='8'),dict(name='NVIDIA_DRIVER_CAPABILITIES',value='compute,utility')]))])
    a.out.write_text(json.dumps(job,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
