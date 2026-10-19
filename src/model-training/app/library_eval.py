"""Evaluate the deployed pipeline on this library against the collector's
ground truth (data/eval/library_manifest.csv):

  retrieval      Recall@k / MRR of /search for caption-style and natural queries
  planner        value of the LLM query planner on time/place queries (smart on vs off)
  duplicates     pairwise precision / recall of near-duplicate groups; best-shot accuracy
  collections    adjusted Rand index between detected events and the real trips
  screenshots    precision / recall of screenshot detection
  concepts       precision / recall of CLIP concept counting at several thresholds
"""

from __future__ import annotations

import csv
import json
import logging
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np
import psycopg
from psycopg.rows import dict_row
from sklearn.metrics import adjusted_rand_score

log = logging.getLogger("glimpse.eval.library")

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
API = os.environ.get("API_BASE_URL", "http://api-service:8000").rstrip("/")
DATABASE_URL = os.environ.get("DATABASE_URL", "")
SEED = 215

CONCEPT_KEYWORDS = {
    # concept prompt -> manifest keywords that mean "this photo shows it"
    "a dog": {"dog", "puppy", "canine"},
    "a cat": {"cat", "kitten"},
    "a beach": {"beach", "coast", "shore", "seashore"},
    "a mountain": {"mountain", "mountain range", "alps", "peak"},
    "food on a plate": {"food", "meal", "dish", "dessert", "breakfast", "lunch", "dinner"},
    "a car": {"car", "automobile", "vehicle"},
    "a flower": {"flower", "blossom", "petal"},
    "snow": {"snow", "snowy"},
    "a sunset": {"sunset", "sunrise", "dusk", "dawn"},
    "a bridge": {"bridge"},
    "a boat": {"boat", "sailboat", "ship", "vessel"},
    "a city skyline": {"skyline", "skyscraper", "downtown", "cityscape"},
}


# ---- ground truth ---------------------------------------------------------------

def load_manifest() -> list[dict]:
    with open(DATA_DIR / "eval" / "library_manifest.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def db_rows() -> list[dict]:
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as conn:
        photos = conn.execute("SELECT id, rel_path, is_screenshot, dup_group_id, event_id, quality, deleted_at FROM photos").fetchall()
        aliases = conn.execute("SELECT rel_path, photo_id FROM photo_aliases").fetchall()
        groups = conn.execute("SELECT id, best_photo_id FROM dup_groups").fetchall()
    return photos, aliases, groups


class Truth:
    def __init__(self):
        self.manifest = load_manifest()
        photos, aliases, groups = db_rows()
        self.id_by_path = {p["rel_path"]: p["id"] for p in photos}
        self.id_by_path.update({a["rel_path"]: a["photo_id"] for a in aliases})
        self.photos = {p["id"]: p for p in photos}
        self.best_by_group = {g["id"]: g["best_photo_id"] for g in groups}
        self.rows = [r for r in self.manifest if r["rel_path"] in self.id_by_path]
        # group key = the base file of a variant/copy, or the file itself
        for r in self.rows:
            r["_id"] = self.id_by_path[r["rel_path"]]
            r["_base"] = r["base_rel_path"] or r["rel_path"]
        self.by_base: dict[str, list[dict]] = defaultdict(list)
        for r in self.rows:
            self.by_base[r["_base"]].append(r)
        log.info("ground truth: %d manifest rows matched to %d photos", len(self.rows), len(self.photos))

    def relevant_ids(self, row: dict) -> set[str]:
        return {x["_id"] for x in self.by_base[row["_base"]]}


# ---- retrieval -------------------------------------------------------------------

def search(client: httpx.Client, query: str, k: int, smart: bool) -> list[str]:
    r = client.post(f"{API}/api/v1/search", json={"query": query, "k": k, "smart": smart})
    r.raise_for_status()
    return [h["photo"]["id"] for h in r.json()["results"]]


def eval_queries(client: httpx.Client, queries: list[dict], smart: bool, k: int = 10) -> dict:
    hits = {1: 0, 5: 0, 10: 0}
    rr = 0.0
    lat = []
    for q in queries:
        t0 = time.perf_counter()
        ids = search(client, q["query"], k, smart)
        lat.append(time.perf_counter() - t0)
        rel = set(q["relevant"])
        rank = next((i for i, pid in enumerate(ids) if pid in rel), None)
        if rank is not None:
            rr += 1.0 / (rank + 1)
            for kk in hits:
                if rank < kk:
                    hits[kk] += 1
    n = max(1, len(queries))
    return {"n": len(queries), **{f"R@{kk}": round(100.0 * v / n, 1) for kk, v in hits.items()}, "MRR": round(rr / n, 3),
            "p50_latency_ms": round(1000 * float(np.median(lat)), 0) if lat else None}


def caption_queries(truth: Truth, n: int = 150) -> list[dict]:
    rng = random.Random(SEED)
    originals = [r for r in truth.rows if r["kind"] == "original" and r["description"]]
    rng.shuffle(originals)
    return [{"query": r["description"], "relevant": sorted(truth.relevant_ids(r)), "source": r["rel_path"]} for r in originals[:n]]


def natural_queries(truth: Truth, path: Path, n_content: int = 60, n_context: int = 40) -> list[dict] | None:
    """Queries phrased the way a person searches, written once by the language
    model from the ground truth and cached; the eval itself never calls the LLM."""
    if path.exists():
        return json.loads(path.read_text())
    try:
        from google import genai
        from google.genai import types
    except Exception:
        log.warning("google-genai not available; skipping natural queries")
        return None
    project = os.environ.get("GCP_PROJECT_ID")
    if not project:
        return None
    rng = random.Random(SEED)
    originals = [r for r in truth.rows if r["kind"] == "original" and r["description"]]
    rng.shuffle(originals)
    picks = originals[: n_content + n_context]
    client = genai.Client(vertexai=True, project=project, location=os.environ.get("GEMINI_LOCATION", "global"))
    schema = {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "object", "properties": {
        "index": {"type": "integer"}, "query": {"type": "string"}}, "required": ["index", "query"]}}}, "required": ["queries"]}
    out: list[dict] = []
    for start in range(0, len(picks), 25):
        batch = picks[start : start + 25]
        lines = []
        for i, r in enumerate(batch):
            want_context = (start + i) >= n_content
            ctx = f" Taken in {r['city'] or r['country']} on {r['taken_at'][:10]}." if want_context else ""
            lines.append(f"{i}. [{'with time/place' if want_context else 'content only'}] {r['description']}.{ctx} keywords: {', '.join(r['keywords'].split('|')[:8])}")
        prompt = ("For each photo below write ONE short query a person would type into their own photo library to find that photo. "
                  "Sound like a real person remembering a moment, 3-9 words, no quotes. For items marked 'with time/place' include a "
                  "natural time or place reference (e.g. 'that foggy morning in Lisbon', 'snow photos from last March'); for 'content only' "
                  "items mention only what is in the picture. Return JSON.\n\n" + "\n".join(lines))
        resp = client.models.generate_content(model=os.environ.get("GEMINI_FAST_MODEL", "gemini-2.5-flash"), contents=prompt,
                                              config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=schema, temperature=0.4))
        for item in json.loads(resp.text)["queries"]:
            r = batch[item["index"]]
            out.append({"query": item["query"].strip(), "relevant": sorted(truth.relevant_ids(r)), "source": r["rel_path"],
                        "kind": "context" if (start + batch.index(r)) >= n_content else "content"})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    log.info("wrote %d natural queries to %s", len(out), path)
    return out


# ---- duplicates / collections / screenshots -------------------------------------

def eval_duplicates(truth: Truth) -> dict:
    gt_pairs: set[tuple[str, str]] = set()
    for members in truth.by_base.values():
        ids = sorted({m["_id"] for m in members if not m["is_screenshot"].lower().startswith("t")})
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                gt_pairs.add((ids[i], ids[j]))
    pred_groups: dict[str, list[str]] = defaultdict(list)
    for p in truth.photos.values():
        if p["dup_group_id"]:
            pred_groups[p["dup_group_id"]].append(p["id"])
    pred_pairs: set[tuple[str, str]] = set()
    for ids in pred_groups.values():
        ids = sorted(ids)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                pred_pairs.add((ids[i], ids[j]))
    tp = len(gt_pairs & pred_pairs)
    precision = tp / max(1, len(pred_pairs))
    recall = tp / max(1, len(gt_pairs))
    # best-shot: within a GT group, the chosen best should be the original or the burst frame
    good_kinds = {"original", "copy"}
    best_ok = best_n = 0
    for base, members in truth.by_base.items():
        if len(members) < 2:
            continue
        ids = {m["_id"] for m in members}
        gid = next((truth.photos[i]["dup_group_id"] for i in ids if truth.photos[i]["dup_group_id"]), None)
        if not gid:
            continue
        best = truth.best_by_group.get(gid)
        if best not in ids:
            continue
        best_n += 1
        kind = next(m for m in members if m["_id"] == best)
        if kind["kind"] in good_kinds or kind["variant_kind"] == "burst":
            best_ok += 1
    return {"gt_groups": sum(1 for m in truth.by_base.values() if len(m) > 1), "pred_groups": len(pred_groups),
            "pair_precision": round(precision, 3), "pair_recall": round(recall, 3),
            "pair_f1": round(2 * precision * recall / max(1e-9, precision + recall), 3),
            "best_shot_accuracy": round(best_ok / max(1, best_n), 3), "best_shot_n": best_n}


def eval_collections(truth: Truth) -> dict:
    labels_true, labels_pred = [], []
    for r in truth.rows:
        p = truth.photos.get(r["_id"])
        if not p or p["is_screenshot"] or not r["trip_id"]:
            continue
        labels_true.append(r["trip_id"])
        labels_pred.append(p["event_id"] or "none")
    ari = adjusted_rand_score(labels_true, labels_pred)
    # purity: share of photos whose event is dominated by their own trip
    by_event: dict[str, list[str]] = defaultdict(list)
    for t, e in zip(labels_true, labels_pred):
        by_event[e].append(t)
    purity = sum(max(v.count(x) for x in set(v)) for v in by_event.values()) / max(1, len(labels_true))
    trips_only = [(t, e) for t, e in zip(labels_true, labels_pred) if t != "home"]
    ari_trips = adjusted_rand_score([t for t, _ in trips_only], [e for _, e in trips_only]) if trips_only else None
    return {"n_photos": len(labels_true), "n_trips_true": len(set(labels_true)), "n_events_pred": len(set(labels_pred)),
            "adjusted_rand_index": round(ari, 3), "adjusted_rand_index_trips_only": round(ari_trips, 3) if ari_trips is not None else None,
            "purity": round(purity, 3)}


def eval_screenshots(truth: Truth) -> dict:
    tp = fp = fn = 0
    for r in truth.rows:
        p = truth.photos.get(r["_id"])
        if not p:
            continue
        gt = r["is_screenshot"].lower().startswith("t")
        pred = bool(p["is_screenshot"])
        tp += gt and pred; fp += pred and not gt; fn += gt and not pred
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(tp / max(1, tp + fp), 3), "recall": round(tp / max(1, tp + fn), 3)}


# ---- concept counting thresholds --------------------------------------------------

def eval_concepts(client: httpx.Client, truth: Truth) -> dict:
    """Score every library photo against each concept via the API's generic tool
    endpoint? No: pull vectors directly so thresholds can be swept offline."""
    import chromadb

    chroma = chromadb.HttpClient(host=os.environ.get("CHROMA_HOST", "chromadb"), port=int(os.environ.get("CHROMA_PORT", "8000")))
    coll = chroma.get_collection(os.environ.get("CHROMA_COLLECTION", "photos"))
    res = coll.get(include=["embeddings"], limit=5000)
    ids, vecs = res["ids"], np.asarray(res["embeddings"], dtype=np.float32)
    idx = {pid: i for i, pid in enumerate(ids)}
    embed = os.environ.get("EMBED_SERVICE_URL", "http://embed-service:8100")
    texts = [f"a photo of {c}" for c in CONCEPT_KEYWORDS]
    tv = np.asarray(client.post(f"{embed}/embed/text", json={"texts": texts}).json()["embeddings"], dtype=np.float32)
    kw_by_id = {r["_id"]: set(r["keywords"].lower().split("|")) for r in truth.rows if r["kind"] != "screenshot"}
    thresholds = [0.20, 0.21, 0.22, 0.23, 0.235, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.30]
    per_concept, agg = {}, {t: {"tp": 0, "fp": 0, "fn": 0} for t in thresholds}
    for c, cv in zip(CONCEPT_KEYWORDS, tv):
        words = CONCEPT_KEYWORDS[c]
        gt = {pid for pid, kws in kw_by_id.items() if kws & words and pid in idx}
        cand = [pid for pid in kw_by_id if pid in idx]
        sims = {pid: float(vecs[idx[pid]] @ cv) for pid in cand}
        rows = {}
        for t in thresholds:
            pred = {pid for pid, s in sims.items() if s >= t}
            tp, fp, fn = len(pred & gt), len(pred - gt), len(gt - pred)
            agg[t]["tp"] += tp; agg[t]["fp"] += fp; agg[t]["fn"] += fn
            rows[str(t)] = {"precision": round(tp / max(1, tp + fp), 3), "recall": round(tp / max(1, tp + fn), 3), "predicted": len(pred)}
        per_concept[c] = {"ground_truth": len(gt), "by_threshold": rows}
    summary = {}
    for t, v in agg.items():
        p = v["tp"] / max(1, v["tp"] + v["fp"]); r = v["tp"] / max(1, v["tp"] + v["fn"])
        summary[str(t)] = {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / max(1e-9, p + r), 3)}
    best = max(summary.items(), key=lambda kv: kv[1]["f1"])
    return {"concepts": per_concept, "micro": summary, "best_f1_threshold": float(best[0]), "best_f1": best[1]["f1"],
            "note": "ground truth = Unsplash keywords contain the concept word; keywords are noisy, so absolute numbers are conservative"}


# ---- chat QA ---------------------------------------------------------------------

def chat_questions(truth: Truth) -> list[dict]:
    # What the app can know: every distinct photo (originals + variants; exact copies are
    # aliases of one photo), and a country only when the file carries GPS.
    rows = [r for r in truth.rows if r["kind"] in ("original", "variant")]
    by_country = defaultdict(int); by_year = defaultdict(int); by_trip = defaultdict(list)
    for r in rows:
        if r["lat"]:
            by_country[r["country"]] += 1
        by_year[r["taken_at"][:4]] += 1
        if r["trip_id"] != "home":
            by_trip[r["trip_name"]].append(r["taken_at"][:10])
    top_country = max(by_country.items(), key=lambda kv: kv[1])
    qs = [
        {"q": f"How many photos did I take in {top_country[0]}?", "answer": str(top_country[1]), "tolerance": 0.15},
        {"q": "Which year did I take the most photos?", "answer": max(by_year.items(), key=lambda kv: kv[1])[0], "tolerance": 0},
    ]
    for name, dates in list(by_trip.items())[:6]:
        qs.append({"q": f"When was my trip to {name.replace(' road trip', '').replace('Ski week in ', '')}? Give the month and year.",
                   "answer": time.strftime("%B %Y", time.strptime(min(dates), "%Y-%m-%d")), "tolerance": 0})
    for year in sorted(by_year)[:3]:
        qs.append({"q": f"How many photos did I take in {year}?", "answer": str(by_year[year]), "tolerance": 0.15})
    return qs


def eval_chat(client: httpx.Client, truth: Truth) -> dict:
    qs = chat_questions(truth)
    results = []
    for q in qs:
        t0 = time.perf_counter()
        try:
            r = client.post(f"{API}/api/v1/chat", json={"message": q["q"]}, timeout=240.0)
            r.raise_for_status()
            body = r.json()
            answer = body["answer"]
            ok = False
            if q["tolerance"]:
                import re
                nums = [int(x.replace(",", "")) for x in re.findall(r"\b\d[\d,]*\b", answer)]
                target = int(q["answer"])
                ok = any(abs(n - target) <= max(1, q["tolerance"] * target) for n in nums)
            else:
                ok = q["answer"].lower() in answer.lower()
            results.append({"question": q["q"], "expected": q["answer"], "answer": answer[:300], "correct": ok,
                            "tool_calls": [t["name"] for t in body["tool_calls"]], "seconds": round(time.perf_counter() - t0, 1)})
        except Exception as e:
            results.append({"question": q["q"], "expected": q["answer"], "answer": f"error: {e}", "correct": False, "seconds": round(time.perf_counter() - t0, 1)})
    acc = sum(r["correct"] for r in results) / max(1, len(results))
    return {"n": len(results), "accuracy": round(acc, 3), "p50_seconds": round(float(np.median([r["seconds"] for r in results])), 1), "items": results}


# ---- entry ----------------------------------------------------------------------------

def run(out_dir: Path, with_chat: bool = True) -> dict:
    truth = Truth()
    client = httpx.Client(timeout=120.0)
    out: dict = {}
    cq = caption_queries(truth)
    out["retrieval_caption_queries"] = eval_queries(client, cq, smart=False)
    log.info("caption queries: %s", out["retrieval_caption_queries"])
    nq = natural_queries(truth, DATA_DIR / "eval" / "queries_natural.json")
    if nq:
        content = [q for q in nq if q.get("kind") == "content"]
        context = [q for q in nq if q.get("kind") == "context"]
        out["retrieval_natural_content"] = eval_queries(client, content, smart=True)
        out["retrieval_natural_context_plain"] = eval_queries(client, context, smart=False)
        out["retrieval_natural_context_planned"] = eval_queries(client, context, smart=True)
        (out_dir / "queries_natural.json").write_text(json.dumps(nq, indent=2, ensure_ascii=False))
        log.info("natural queries: content %s | context plain %s | context planned %s", out["retrieval_natural_content"],
                 out["retrieval_natural_context_plain"], out["retrieval_natural_context_planned"])
    (out_dir / "queries_caption.json").write_text(json.dumps(cq, indent=2, ensure_ascii=False))
    out["duplicates"] = eval_duplicates(truth); log.info("duplicates: %s", out["duplicates"])
    out["collections"] = eval_collections(truth); log.info("collections: %s", out["collections"])
    out["screenshots"] = eval_screenshots(truth); log.info("screenshots: %s", out["screenshots"])
    out["concepts"] = eval_concepts(client, truth); log.info("concepts: best threshold %s (F1 %s)", out["concepts"]["best_f1_threshold"], out["concepts"]["best_f1"])
    if with_chat:
        out["chat"] = eval_chat(client, truth); log.info("chat: accuracy %s", out["chat"]["accuracy"])
    (out_dir / "library_eval.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out
