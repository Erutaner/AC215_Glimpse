# Glimpse experiments — 2026-10-19 07:18 UTC

## Zero-shot retrieval benchmarks (cuda, NVIDIA GeForce RTX 4050 Laptop GPU)

Text→image and image→text recall on the standard test splits. Published zero-shot figures (OpenAI weights) are the floor we must match.

| Model | Dataset | T→I R@1 | T→I R@5 | T→I R@10 | Published T→I R@5 | I→T R@5 | images/s | dim |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ViT-B-32-quickgelu/openai | coco_5k | 30.43 | 55.98 | 66.89 | 56.0 | 75.0 | 31.4 | 512 |
| ViT-L-14-quickgelu/openai | coco_5k | 36.52 | 61.04 | 71.12 | 61.0 | 79.34 | 44.2 | 768 |
| ViT-B-16-SigLIP/webli | coco_5k | 47.76 | 72.45 | 81.01 | — | 85.44 | 79.5 | 768 |
| ViT-B-32-quickgelu/openai | flickr30k_1k | 58.76 | 83.46 | 90.02 | — | 94.9 | 81.7 | 512 |
| ViT-L-14-quickgelu/openai | flickr30k_1k | 64.92 | 87.24 | 92.02 | — | 97.4 | 41.3 | 768 |
| ViT-B-16-SigLIP/webli | flickr30k_1k | 74.7 | 92.26 | 95.62 | — | 98.0 | 30.8 | 768 |

Our ViT-B/32 and ViT-L/14 numbers on COCO reproduce the published zero-shot figures exactly, which is the check that the embedding pipeline is correct. SigLIP ViT-B/16 is clearly stronger at the same cost, a candidate for MS3 (its logits are sigmoid-scaled, so concept thresholds would be re-calibrated with the library harness). The 41.3 % Flickr30k figure quoted in our pitch (CLIP-as-service) does not follow the standard 1k-test protocol; the Flickr results above are consistent with the CLIP paper.

## This library (ground truth from the collector manifest)

### Search

| Query set | n | R@1 | R@5 | R@10 | MRR | p50 latency |
| --- | --- | --- | --- | --- | --- | --- |
| Caption-style (Unsplash descriptions), planner off | 150 | 43.3 | 70.0 | 77.3 | 0.541 | 51 ms |
| Natural, content only (LLM-written), planner on | 60 | 33.3 | 68.3 | 78.3 | 0.471 | 51 ms |
| Natural with time/place, planner OFF | 40 | 30.0 | 60.0 | 77.5 | 0.446 | 40 ms |
| Natural with time/place, planner ON | 40 | 45.0 | 60.0 | 67.5 | 0.528 | 1269 ms |

Relevance is strict: only the source photo (and its exact copies / burst variants) counts as a hit, so these numbers are a lower bound — many libraries contain several photos that satisfy a query.

### Near-duplicate detection

| GT groups | Predicted groups | Pair precision | Pair recall | Pair F1 | Best-shot accuracy |
| --- | --- | --- | --- | --- | --- |
| 77 | 74 | 0.841 | 0.988 | 0.909 | 0.884 (n=69) |

### Trips & events

| Photos | True trips | Detected events | ARI | ARI (trips only) | Purity |
| --- | --- | --- | --- | --- | --- |
| 947 | 24 | 252 | 0.135 | 0.602 | 0.998 |

Home photos are one 'trip' in the ground truth but many short events in the app by design, which lowers the overall ARI; the trips-only ARI is the fair number.

### Screenshot detection

| TP | FP | FN | Precision | Recall |
| --- | --- | --- | --- | --- |
| 14 | 0 | 0 | 1.0 | 1.0 |

### Concept counting thresholds (micro-averaged over concepts)

| Cosine threshold | Precision | Recall | F1 |
| --- | --- | --- | --- |
| 0.2 | 0.123 | 0.956 | 0.218 |
| 0.21 | 0.171 | 0.92 | 0.288 |
| 0.22 | 0.248 | 0.874 | 0.387 |
| 0.23 | 0.363 | 0.796 | 0.498 |
| 0.235 | 0.435 | 0.762 | 0.554 |
| 0.24 | 0.496 | 0.71 | 0.584 |
| 0.25 | 0.631 | 0.58 | 0.605 |
| 0.26 | 0.734 | 0.43 | 0.542 |
| 0.27 | 0.802 | 0.28 | 0.415 |
| 0.28 | 0.828 | 0.125 | 0.217 |
| 0.29 | 0.783 | 0.044 | 0.084 |
| 0.3 | 1.0 | 0.01 | 0.02 |

Best F1 at threshold **0.25** (F1 0.605). ground truth = Unsplash keywords contain the concept word; keywords are noisy, so absolute numbers are conservative.

### Photo assistant

11 questions with answers computed from the ground truth: accuracy **1.0**, median 30.2 s per answer.

| Question | Expected | Correct | Tools |
| --- | --- | --- | --- |
| How many photos did I take in United States? | 430 | ✓ | count_photos, photo_stats |
| Which year did I take the most photos? | 2024 | ✓ | photo_stats |
| When was my trip to Silverthorne? Give the month and year. | March 2023 | ✓ | list_photos, photo_stats |
| When was my trip to Yosemite? Give the month and year. | June 2023 | ✓ | list_collections, search_photos |
| When was my trip to Switzerland? Give the month and year. | July 2023 | ✓ | list_collections, list_photos |
| When was my trip to New Zealand? Give the month and year. | January 2024 | ✓ | list_collections, photo_stats, list_photos |
| When was my trip to Berlin? Give the month and year. | April 2024 | ✓ | list_photos |
| When was my trip to Norway? Give the month and year. | June 2024 | ✓ | list_collections, photo_stats, list_photos |
| How many photos did I take in 2023? | 160 | ✓ | count_photos |
| How many photos did I take in 2024? | 283 | ✓ | count_photos |
| How many photos did I take in 2025? | 263 | ✓ | count_photos |
