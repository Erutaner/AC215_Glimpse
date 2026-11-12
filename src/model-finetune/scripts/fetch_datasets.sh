#!/usr/bin/env bash
# Stage 1 of the fine-tuning data: download the public datasets and mirror the
# original images to Cloud Storage.
#
#   TextCaps  (Sidorov et al., ECCV 2020): captions + TextVQA Rosetta OCR tokens
#             for train and val; images are the TextVQA train/val set (Open Images).
#   COCO      val2017: 5,000 images with five captions each.
#
# Run it on a machine with fast network and ~20 GB of free disk (the dev VM or
# Cloud Shell), authenticated with write access to the bucket:
#
#   BUCKET=gs://glimpse-512102-data bash scripts/fetch_datasets.sh
#
# Every step is idempotent: finished downloads are skipped and the upload is an
# rsync, so the script can be re-run after an interruption.
set -euo pipefail

BUCKET="${BUCKET:-gs://glimpse-512102-data}"
PREFIX="${PREFIX:-datasets}"
WORK="${WORK:-$HOME/ms3-data}"

TEXTCAPS=https://dl.fbaipublicfiles.com/textvqa/data/textcaps
TEXTVQA=https://dl.fbaipublicfiles.com/textvqa
COCO=http://images.cocodataset.org

mkdir -p "$WORK/raw" && cd "$WORK/raw"

fetch() {  # fetch URL FILE: resumable download, skipped when FILE already exists
  local url=$1 out=$2
  if [ -s "$out" ]; then
    echo "have $out"
    return
  fi
  echo "downloading $out"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$out.part" "$url"
  mv "$out.part" "$out"
}

fetch "$TEXTCAPS/TextCaps_0.1_train.json"            TextCaps_0.1_train.json
fetch "$TEXTCAPS/TextCaps_0.1_val.json"              TextCaps_0.1_val.json
fetch "$TEXTVQA/data/TextVQA_Rosetta_OCR_v0.2_train.json" TextVQA_Rosetta_OCR_v0.2_train.json
fetch "$TEXTVQA/data/TextVQA_Rosetta_OCR_v0.2_val.json"   TextVQA_Rosetta_OCR_v0.2_val.json
fetch "$COCO/annotations/annotations_trainval2017.zip"    annotations_trainval2017.zip
fetch "$COCO/zips/val2017.zip"                            val2017.zip
fetch "$TEXTVQA/images/train_val_images.zip"              train_val_images.zip

extract() {  # extract ZIP MARKER_DIR [MEMBER_PREFIX]: unzip once, with python (no unzip needed)
  local zip=$1 marker=$2 member=${3:-}
  if [ -d "$marker" ] && [ -f "$marker/.extracted" ]; then
    echo "have $marker/"
    return
  fi
  echo "extracting $zip"
  python3 - "$zip" "$member" <<'PY'
import sys, zipfile
path, prefix = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(path) as z:
    names = [n for n in z.namelist() if n.startswith(prefix)] if prefix else z.namelist()
    z.extractall(".", members=names)
    print(f"  {len(names)} entries")
PY
  mkdir -p "$marker" && touch "$marker/.extracted"
}

extract train_val_images.zip train_images
extract val2017.zip val2017
extract annotations_trainval2017.zip annotations annotations/captions_val2017.json

echo "TextCaps/TextVQA images: $(find train_images -name '*.jpg' | wc -l)"
echo "COCO val2017 images:     $(find val2017 -name '*.jpg' | wc -l)"

echo "uploading originals to $BUCKET/$PREFIX"
gcloud storage rsync -r --exclude '\.extracted$' train_images "$BUCKET/$PREFIX/textcaps/train_images"
gcloud storage rsync -r --exclude '\.extracted$' val2017      "$BUCKET/$PREFIX/coco/val2017"
for f in TextCaps_0.1_train.json TextCaps_0.1_val.json \
         TextVQA_Rosetta_OCR_v0.2_train.json TextVQA_Rosetta_OCR_v0.2_val.json; do
  gcloud storage cp -n "$f" "$BUCKET/$PREFIX/textcaps/annotations/$f"
done
gcloud storage cp -n annotations/captions_val2017.json "$BUCKET/$PREFIX/coco/annotations/captions_val2017.json"

echo "STAGE1_DONE"
