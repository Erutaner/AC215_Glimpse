# Spot preparation patch record

This record supplements the prior resumed-preparation/recovery reports without
altering their historical evidence. Latest instructions prohibit local inference
and cloud mutations; all execution commands are proposed only.

Implemented:

- remote_eval.py: phase/model/dataset selection, one process per combination,
  immediate upload with completion marker last, unique UUID attempts, stop on
  failure, actual host/cgroup available-memory guard, RSS/GPU diagnostics.
- render_vertex_job.py: explicit SPOT, one n1-highmem-8 / T4, 100 GiB SSD,
  bounded smoke/full runtime, no internal-error retry request, manual reruns.
- prepare_full_handoff.py / full-data-inventory.json: existing validated image
  identities checked against decode ledgers, exact portable full galleries,
  saved split IDs, independently verified streaming TAR member hashes.
- cloudbuild.yaml / build.gcloudignore: remote-only GPU container build, scoped
  build identity, small filtered context. Existing Dockerfile/lock retain the
  explicit CUDA-wheel installation that bypasses Linux CPU uv source rules.
- export_comparison.py: all attempts, completion status, gallery/model identity,
  metrics/CIs/runtime/hardware and source fingerprints; smoke/full separate.
- package_code.py: compact handoff containing reviewed code/tests/docs and
  inventories, excluding images, caches, weights and credentials.
- tests/test_remote_handoff.py and current/historical handoff pointers updated.

No changes to Wendy's model/checkpoint mappings, QuickGELU correction,
preprocessing/tokenizers, precision, ranking/bootstrap definitions, TextCaps
splits/validation workflow, COCO content, CUDA environment, MS2 or DVC config.

Verification: 40 tests, package metadata consistency (76 packages), model-free
smoke/full planning and payload rendering, full bundle source/archive hashes.
See README.md for exact commands and validation.json for machine-readable facts.
No Docker build, live cloud access, IAM changes, provision/upload/job/inference,
commit or push. Await scoped setup/spending authorization, actual principal,
name/retention/cancellation-owner confirmation and built image digest/Spot capacity.
