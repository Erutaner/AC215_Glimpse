# Intermediate MS3 checkpoint - November 12, 2026

This feature-branch checkpoint publishes the reviewed MS3 evaluation/preparation
work and verified baseline provenance. It is an intermediate milestone checkpoint:
**SigLIP is the leading baseline; final selection awaits fine-tuned comparisons.**
The near-duplicate audit remains explicitly pending. The saved seed-42 split
membership and reserved official TextCaps validation have not changed.

The complete baseline findings, recovery/resume integration and reused 68-test
evidence remain in the [baseline handoff](../../2026-11-11/baseline-integration/README.md).
Full comparison and smoke results remain in separate files/directories. Wendy
Wang supplied and owns the shared evaluator; the attributed team-adapted copy is
in src/glimpse-eval. Romy owns dataset preparation and candidate evaluation.

## Verified shared cloud publication facts

Romy provided these verified cloud facts for this publication update; no cloud
dataset reads, downloads or modifications were performed by this local task.

| Asset | Shared location |
|---|---|
| Existing TextCaps images | gs://glimpse-512102-data/datasets/textcaps/train_images/ |
| Published COCO 2014 Karpathy 5K | gs://glimpse-512102-data/datasets/coco/karpathy5k/ |
| Karpathy GCS-image manifest | gs://glimpse-512102-data/datasets/manifests/coco_karpathy5k_test.jsonl |
| Karpathy provenance/checksums | gs://glimpse-512102-data/datasets/coco/karpathy5k/publication.json |

The Karpathy publication preserves all **5,000 images and 25,010 captions**.
Existing COCO val2017 was not changed. The Karpathy protocol is the MS2-compatible
5K full gallery, not val2017 or independent 1K galleries. Existing DVC remotes
remain untouched. The shared data bucket is distinct from the personal-project
evaluation results bucket in ac215-508622.

## Ji's exact saved TextCaps inputs

Published artifact (local copy: **tmp/remote-handoff/ji-textcaps-inputs.zip**; no images,
weights, environments or credentials). The ZIP is an ignored distribution artifact,
not a Git-tracked dataset. [Its publication record](ji-textcaps-inputs.json) records
the ZIP SHA-256/size and separate original versus rewritten manifest checksums.

Successful publication confirmed by Romy: the ZIP and all seven contained files
were uploaded under
`gs://glimpse-512102-data/datasets/textcaps/splits/ms3_seed42_58e3cac9/`
and verified against their local sizes and MD5 checksums. ZIP SHA-256:
`304fc60543a5d1fe811a61515fb0cb8e482d29f6a6ed51679e3344aec4922fc7`.
These publication checks were supplied by Romy; this documentation update did
not repeat cloud verification or upload any objects.

ZIP members:

- train.jsonl: exact saved local bytes, **19,757 images / 98,701 captions**.
- development.jsonl: exact saved local bytes, **2,196 / 10,973**.
- split_ids.json: exact saved membership and seed authority.
- gcs/train.jsonl and gcs/development.jsonl: the same records with only image paths
  changed to the existing shared TextCaps image prefix above. IDs, captions,
  metadata, key/record/caption ordering and membership are preserved.
- CHECKSUMS.json: every other member's SHA-256, distinct original/rewritten hashes,
  counts and saved audit identity.
- README.md: concise usage/access instructions and the fine-tuning split warning.

The exporter checks against
reports/ms3/2026-11-11/baseline-integration/ji-inputs-and-split-audit.json,
then reads every completed ZIP member back and verifies record-by-record that
only image paths changed. Fixed ZIP metadata makes the artifact reproducible.
No split was regenerated. Exact local manifest bytes are preserved separately
from the rewritten copies, so their fingerprints are not conflated.

**The shared original textcaps_train.jsonl includes development images and must
not be used wholesale for this fine-tuning split.** Ji should train with the saved
train.jsonl (or its GCS-path copy), and evaluate development with the matching
development manifest. The GCS variants refer to already shared images, so a new
training-image upload is unnecessary. Ji can obtain the ZIP or its seven files
from the verified split publication prefix above. No teammate message or new
upload was performed by this documentation update.

Keep relative manifests in data/textcaps/manifests/ if using local images in
data/textcaps/images/train_images/. Alternatively, extract the ZIP and pass the
local gcs/train.jsonl or gcs/development.jsonl to a GCS-capable loader. Wendy's
load_manifest reads a local manifest whose image fields may be gs:// URIs.
Original local and GCS-image manifests intentionally have different fingerprints:
use the same manifest variant for all models within a comparison. Preserve and
cite the published original-to-GCS checksum mapping when relating results.
For Wendy's paired comparison against the existing baseline artifacts, evaluate
fine-tuned models with the original development manifest and the existing full
evaluation bundle/layout. That preserves the baseline dataset fingerprint. GCS
variants are useful for training/cloud image access, but Wendy's compare command
correctly rejects a different manifest fingerprint; do not relabel saved results
to bypass that check. No baseline inference needs repeating for this ZIP export.

## Scope and publication checks

The staged scope comprises the attributed evaluator, MS3 preparation and cloud-run
scripts, pinned dependency/reproduction files, tests, saved split IDs, verified
full/smoke results and provenance, and relevant historical/current handoffs.
The immutable original source-code archive inside baseline-results is retained
as verified provenance; it contains code/reports, not images or model weights.
Temporary handoff TAR/ZIPs remain under ignored tmp/. Dataset images/manifests,
weights, caches, environments, credentials and the large local decode-event ledger
remain outside Git. Public GCS paths, service-account identifiers, input hashes
and compact rank files are provenance rather than credentials/model weights.
Scoped .gitattributes rules preserve the exact bytes of checksum-bearing MS3
reports and reviewed scripts across Windows/Linux clones. Historical patch
context/line endings are retained instead of changing audited evidence merely
to satisfy whitespace normalization.

Executed in the existing MS3 checkout using native Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/ms3/package_ji_inputs.py
.\.venv\Scripts\python.exe -m pytest tests/test_ji_inputs.py -q
```

Five new export tests passed, including full saved counts/membership, original
bytes and hashes, GCS path-only rewriting, Unicode/metadata/key ordering, invalid
association rejection and deterministic ZIP reproduction. The previous 68 passing
tests and full result/split verification evidence were reused; model execution
was not repeated. Source/dataset fingerprints, evaluation protocol, environment
pins and DVC configuration are preserved. No inference, dataset download,
dependency reinstall or container rebuild was performed.

Git publication targets milestone3 with upstream tracking, based on reviewed
ms3-preparation work. Origin was fetched and milestone3 was absent at inspection;
milestone2 remains at 048390f3b7ba677699a8cc62d3c5ff47c1794f91. Publication uses
a normal push, with no force push or merge. The commit containing this report is
the intermediate checkpoint; its exact SHA is returned after publication.

Remaining scientific work: near-duplicate audit before fine-tuning, team split
ratification, Ji's fine-tuned checkpoints and training provenance, matched full
development/COCO evaluation with Wendy's framework, and agreed final selection
followed by the reserved official-validation evaluation. The completed baseline
comparison and shared-data publication do not constitute final model selection.
