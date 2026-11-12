# Evaluation framework attribution

Wendy Wang supplied the original glimpse-eval package and tests for the AC215
Glimpse project. Wendy owns the shared evaluation framework used for baseline
comparison, fine-tuning evaluation and final model selection.

Original supplied archive: MS3/glimpse-eval.zip, SHA-256
202d23a367b189b814512a1fd1299899ac4c44798c0f886f10c6044fed8b14a6.
Romy Li owns dataset preparation, saved splits and candidate-model evaluation.

The team-adapted copy preserves Wendy's retrieval definitions and bootstrap
methods. Reviewed adaptations include OpenAI QuickGELU model mappings, declared
tokenizer dependencies, architecture-aware cache fingerprints, bounded image
handling, and documentation of the MS2-compatible COCO Karpathy 5K adapter.
Repository-level scripts provide data preparation, resource guards, cloud
execution, completed-combination reuse and result handoff around this evaluator.

See reports/ms3/wendy-changes.patch and the dated MS3 handoffs for the change
record. The project team is Ji Zhang, Wendy Wang, Douglas Jiang and Romy Li.
