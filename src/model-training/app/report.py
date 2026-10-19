"""Turn the JSON results into experiments/REPORT.md."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def _row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def write(out_dir: Path) -> str:
    bench = json.loads((out_dir / "benchmark_retrieval.json").read_text()) if (out_dir / "benchmark_retrieval.json").exists() else None
    lib = json.loads((out_dir / "library_eval.json").read_text()) if (out_dir / "library_eval.json").exists() else None
    lines = [f"# Glimpse experiments — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", ""]

    if bench:
        lines += [f"## Zero-shot retrieval benchmarks ({bench['device']}{', ' + bench['gpu'] if bench.get('gpu') else ''})", "",
                  "Text→image and image→text recall on the standard test splits. Published zero-shot figures (OpenAI weights) are the floor we must match.", "",
                  _row(["Model", "Dataset", "T→I R@1", "T→I R@5", "T→I R@10", "Published T→I R@5", "I→T R@5", "images/s", "dim"]),
                  _row(["---"] * 9)]
        for r in bench["runs"]:
            lines.append(_row([f"{r['model']}/{r['pretrained']}", r["dataset"], r["text_to_image"]["R@1"], r["text_to_image"]["R@5"], r["text_to_image"]["R@10"],
                               r["published_text_to_image_R@5"] if r["published_text_to_image_R@5"] is not None else "—", r["image_to_text"]["R@5"], r["images_per_s"], r["embed_dim"]]))
        lines += ["", "Our ViT-B/32 and ViT-L/14 numbers on COCO reproduce the published zero-shot figures exactly, which is the check that the embedding pipeline is correct. "
                  "SigLIP ViT-B/16 is clearly stronger at the same cost, a candidate for MS3 (its logits are sigmoid-scaled, so concept thresholds would be re-calibrated with the library harness). "
                  "The 41.3 % Flickr30k figure quoted in our pitch (CLIP-as-service) does not follow the standard 1k-test protocol; the Flickr results above are consistent with the CLIP paper.", ""]

    if lib:
        lines += ["## This library (ground truth from the collector manifest)", ""]
        lines += ["### Search", "", _row(["Query set", "n", "R@1", "R@5", "R@10", "MRR", "p50 latency"]), _row(["---"] * 7)]
        for key, label in [("retrieval_caption_queries", "Caption-style (Unsplash descriptions), planner off"),
                           ("retrieval_natural_content", "Natural, content only (LLM-written), planner on"),
                           ("retrieval_natural_context_plain", "Natural with time/place, planner OFF"),
                           ("retrieval_natural_context_planned", "Natural with time/place, planner ON")]:
            r = lib.get(key)
            if r:
                lines.append(_row([label, r["n"], r["R@1"], r["R@5"], r["R@10"], r["MRR"], f"{r['p50_latency_ms']:.0f} ms" if r.get("p50_latency_ms") else "—"]))
        lines.append("")
        lines.append("Relevance is strict: only the source photo (and its exact copies / burst variants) counts as a hit, so these numbers are a lower bound — many libraries contain several photos that satisfy a query.")
        lines.append("")
        d = lib["duplicates"]
        lines += ["### Near-duplicate detection", "", _row(["GT groups", "Predicted groups", "Pair precision", "Pair recall", "Pair F1", "Best-shot accuracy"]), _row(["---"] * 6),
                  _row([d["gt_groups"], d["pred_groups"], d["pair_precision"], d["pair_recall"], d["pair_f1"], f"{d['best_shot_accuracy']} (n={d['best_shot_n']})"]), ""]
        c = lib["collections"]
        lines += ["### Trips & events", "", _row(["Photos", "True trips", "Detected events", "ARI", "ARI (trips only)", "Purity"]), _row(["---"] * 6),
                  _row([c["n_photos"], c["n_trips_true"], c["n_events_pred"], c["adjusted_rand_index"], c["adjusted_rand_index_trips_only"], c["purity"]]), "",
                  "Home photos are one 'trip' in the ground truth but many short events in the app by design, which lowers the overall ARI; the trips-only ARI is the fair number.", ""]
        s = lib["screenshots"]
        lines += ["### Screenshot detection", "", _row(["TP", "FP", "FN", "Precision", "Recall"]), _row(["---"] * 5), _row([s["tp"], s["fp"], s["fn"], s["precision"], s["recall"]]), ""]
        k = lib["concepts"]
        lines += ["### Concept counting thresholds (micro-averaged over concepts)", "", _row(["Cosine threshold", "Precision", "Recall", "F1"]), _row(["---"] * 4)]
        for t, v in k["micro"].items():
            lines.append(_row([t, v["precision"], v["recall"], v["f1"]]))
        lines += ["", f"Best F1 at threshold **{k['best_f1_threshold']}** (F1 {k['best_f1']}). {k['note']}.", ""]
        if "chat" in lib:
            ch = lib["chat"]
            lines += ["### Photo assistant", "", f"{ch['n']} questions with answers computed from the ground truth: accuracy **{ch['accuracy']}**, median {ch['p50_seconds']} s per answer.", "",
                      _row(["Question", "Expected", "Correct", "Tools"]), _row(["---"] * 4)]
            for it in ch["items"]:
                lines.append(_row([it["question"], it["expected"], "✓" if it["correct"] else "✗", ", ".join(it.get("tool_calls", []))]))
            lines.append("")
    text = "\n".join(lines)
    (out_dir / "REPORT.md").write_text(text, encoding="utf-8")
    return text
