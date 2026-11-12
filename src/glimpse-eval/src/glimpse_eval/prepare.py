"""Converters from public datasets to the manifest format.

COCO: the 5,000 images of val2017 with their human captions (first 5 per
image, the usual protocol).

TextCaps: captions JSON (TextCaps_0.1_val.json etc.) plus, optionally, the
TextVQA Rosetta OCR file for the same split. Each caption gets a
`mentions_text` flag: True when the caption quotes text that is visible in
the image. This flag is the slice we use to test whether fine-tuning on
TextCaps helps where we claim it does.
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from pathlib import Path

from .manifest import write_manifest

_STOP = {
    "a", "an", "the", "of", "and", "or", "to", "in", "on", "at", "for", "with", "is",
    "are", "it", "its", "this", "that", "by", "from", "as", "be", "has", "have",
}
_TOKEN = re.compile(r"[a-z0-9']+")
_QUOTED = re.compile(r"[\"“”'‘’]([^\"“”'‘’]{2,})[\"“”'‘’]")
_TEXT_WORDS = re.compile(
    r"\b(says|saying|reads|reading|written|writing|labeled|labelled|label|logo|brand|"
    r"titled|title|word|words|text|letters|number|numbers|sign that|that says)\b",
    re.IGNORECASE,
)


def tokens(text: str) -> set[str]:
    return {t.strip("'") for t in _TOKEN.findall(text.lower()) if len(t.strip("'")) >= 2}


def mentions_text(caption: str, ocr_tokens: list[str] | None = None) -> tuple[bool, str]:
    """Decide whether a caption refers to text visible in the image.

    With OCR tokens for the image, a caption counts when it shares a
    non-stopword token with the OCR output. Without OCR, fall back to a
    lexical heuristic (quoted strings, digits, words like "says" or "logo").
    Returns (flag, source) so results can report how the slice was built.
    """
    if ocr_tokens:
        ocr = {t for tok in ocr_tokens for t in tokens(tok)} - _STOP
        return bool(tokens(caption) & ocr), "ocr"
    if _QUOTED.search(caption) or _TEXT_WORDS.search(caption) or re.search(r"\d", caption):
        return True, "heuristic"
    if re.search(r"(?<!^)\b[A-Z]{2,}\b", caption):
        return True, "heuristic"
    return False, "heuristic"


def coco(captions_json: str | Path, images_dir: str, out: str | Path,
         max_captions: int = 5, limit: int | None = None) -> Path:
    data = json.loads(Path(captions_json).read_text())
    by_image: "OrderedDict[int, dict]" = OrderedDict()
    for img in sorted(data["images"], key=lambda r: r["id"]):
        by_image[img["id"]] = {"image_id": str(img["id"]),
                               "image": f"{images_dir.rstrip('/')}/{img['file_name']}",
                               "captions": []}
    for ann in sorted(data["annotations"], key=lambda r: r["id"]):
        rec = by_image.get(ann["image_id"])
        if rec is not None and len(rec["captions"]) < max_captions:
            rec["captions"].append(ann["caption"].strip())
    records = [r for r in by_image.values() if r["captions"]]
    if limit:
        records = records[:limit]
    for r in records:
        r["caption_meta"] = [{"mentions_text": mentions_text(c)[0]} for c in r["captions"]]
    return write_manifest(records, out)


def textcaps(captions_json: str | Path, images_dir: str, out: str | Path,
             ocr_json: str | Path | None = None, max_captions: int = 5,
             limit: int | None = None) -> Path:
    data = json.loads(Path(captions_json).read_text())["data"]
    ocr: dict[str, list[str]] = {}
    if ocr_json:
        for rec in json.loads(Path(ocr_json).read_text())["data"]:
            ocr[str(rec["image_id"])] = list(rec.get("ocr_tokens") or [])
    by_image: "OrderedDict[str, dict]" = OrderedDict()
    for row in data:
        iid = str(row["image_id"])
        rec = by_image.setdefault(iid, {
            "image_id": iid,
            "image": f"{images_dir.rstrip('/')}/{row['image_name']}.jpg",
            "captions": [],
        })
        candidates = [row.get("caption_str")] + list(row.get("reference_strs") or [])
        for cap in candidates:
            if cap and cap.strip() and cap.strip() not in rec["captions"] \
                    and len(rec["captions"]) < max_captions:
                rec["captions"].append(cap.strip())
    records = [r for r in by_image.values() if r["captions"]]
    if limit:
        records = records[:limit]
    for r in records:
        metas = []
        for c in r["captions"]:
            flag, source = mentions_text(c, ocr.get(r["image_id"]))
            metas.append({"mentions_text": flag, "slice_source": source})
        r["caption_meta"] = metas
    return write_manifest(records, out)
