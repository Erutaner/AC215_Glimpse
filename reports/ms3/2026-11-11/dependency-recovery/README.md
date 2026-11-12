# Dependency recovery completed, November 11, 2026

The corrected monitored Transformers install and the separate PyArrow install
both exited successfully. Dependency consistency, imports and the separate CUDA
tensor check passed. COCO preparation and model evaluation remain suspended.

## Verified environment

| Package | Installed version |
|---|---|
| torch | 2.6.0+cu124 |
| torchvision | 0.21.0+cu124 |
| open_clip_torch | 2.29.0 |
| transformers | 4.47.1 |
| huggingface_hub | 0.36.2 |
| tokenizers | 0.21.4 |
| pyarrow | 21.0.0 |

The only existing-package version change was huggingface_hub 2.4.0 to 0.36.2.
Transformers, tokenizers and PyArrow were added. All other pre-existing package
versions match the preserved snapshot. All 76 installed packages pass uv pip
check. Separate short processes imported Transformers/AutoTokenizer/tokenizers,
PyArrow, and torch/torchvision. The CUDA check returned 2.0 from a one-element
operation on the NVIDIA GeForce RTX 4060 Laptop GPU using CUDA 12.4.

reports/ms3/requirements-windows.txt now pins the successfully installed versions.
Its previous content is preserved in requirements-windows.before-recovery.txt.
The original before.json, before-packages.json, compatibility constraints,
previous failed-launch logs and attempt marker are retained.

## Launch verification and attempt history

VSCode was allowed to remain open. Preflight recorded 3.705 GiB available RAM
and 71.45 percent commit utilization at 16:08:51 ET. The corrected launcher
resolves the Python executable and constraint file under the MS3 checkout and
uses that checkout as WorkingDirectory. It passes relative paths without spaces.
The prior path-handling failure is preserved as transformers-result.json and
transformers-install.stderr.log.

The first corrected dry run resolved the expected packages, but the wrapper
lost its short-lived process exit code. The wrapper was corrected to retain
Process.Handle immediately after Start-Process. A second dry run through that
same mechanism exited 0 and confirmed only the approved package changes.
Both dry-run records are retained. Each package then received one real corrected
installation attempt under the corrected-2 record name.

Transformers installation ran from 16:09:57 to 16:10:11 ET and exited 0.
PyArrow ran separately from 16:10:40 to 16:10:45 ET and exited 0. The original
cache-rename failure did not recur. AutoTokenizer class import was checked.
Actual tokenizer construction and candidate-model execution remain future work.

The Transformers import emitted a one-time cache-migration notice, reporting
zero items. No model or dataset assets were downloaded during this recovery.

## Resource observations

| Installation | Minimum available RAM | Maximum commit | Peak installer resident memory | Peak installer paged memory |
|---|---|---|---|---|
| Transformers | 3.548 GiB | 72.064% | 40.395 MiB | 71.047 MiB |
| PyArrow | 3.593 GiB | 71.115% | 34.047 MiB | 60.953 MiB |

System memory was sampled approximately every two seconds while an installer
ran. Installer peak counters reflect Windows process counters observed during
sampling. The minimum launch requirement is 3 GiB available RAM. During
installation the guard stops below 1 GiB available RAM or above 90 percent
commit. Neither limit was crossed. Full samples and stdout/stderr are retained
for each corrected-2 attempt. Protected TextCaps split IDs, all five manifests,
and the memory-efficient validator match their pre-change SHA-256 values.

## Exact commands

Commands run from Final Project/MS3/AC215-Glimpse in native Windows PowerShell.
The existing external cache is
C:\Users\Romy\AppData\Local\AC215-Glimpse\uv-recovery-20261111.
The wrapper sets UV_CONCURRENT_DOWNLOADS=1, UV_CONCURRENT_INSTALLS=1 and
--link-mode copy. It records the resolved Python, constraints, working directory,
cache, executable and argument list in each attempt marker.

```powershell
& ./scripts/ms3/recover_dependencies.ps1 -Package transformers -Attempt corrected-2 -DryRun
& ./scripts/ms3/recover_dependencies.ps1 -Package transformers -Attempt corrected-2
& ./scripts/ms3/recover_dependencies.ps1 -Package pyarrow -Attempt corrected-2 -DryRun
& ./scripts/ms3/recover_dependencies.ps1 -Package pyarrow -Attempt corrected-2
```

The actual uv arguments after resolution of WorkingDirectory were

```powershell
uv pip install --python .venv/Scripts/python.exe --link-mode copy --constraint tmp/ms3-compatible-constraints.txt transformers==4.47.1 huggingface_hub==0.36.2
uv pip install --python .venv/Scripts/python.exe --link-mode copy --constraint tmp/ms3-compatible-constraints.txt pyarrow==21.0.0 huggingface_hub==0.36.2
```

Saved attempt markers prevent accidental repetition of these records. A new
explicitly authorized attempt needs its own unique record name.

Checks used separate Python processes and the following commands

```powershell
uv pip check --python .venv/Scripts/python.exe
& .venv/Scripts/python.exe -c "import json,transformers,tokenizers; from transformers import AutoTokenizer; print(json.dumps({'transformers':transformers.__version__,'tokenizers':tokenizers.__version__,'AutoTokenizer_imported':True}))"
& .venv/Scripts/python.exe -c "import json,pyarrow; print(json.dumps({'pyarrow':pyarrow.__version__}))"
& .venv/Scripts/python.exe -c "import json,torch,torchvision; assert torch.cuda.is_available(); print(json.dumps({'torch':torch.__version__,'torchvision':torchvision.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'tensor_result':(torch.ones(1,device='cuda')+1).cpu().item()}))"
```

corrected-2-verification.json records versions, expected package changes,
protected-file identities, resource observations and check results. Raw logs
and process-launch records use the transformers-corrected-2 and
pyarrow-corrected-2 prefixes. Previous failed-launch artifacts remain available.
