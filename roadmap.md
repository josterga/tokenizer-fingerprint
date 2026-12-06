# Roadmap

## Current progress
<!-- updated 2026-12-06 -->
Drift fingerprints for 11 tokenizers (Hugging Face and local Ollama models), a vocabulary-overlap check for reused tokenizers, cross-tokenizer benchmarks, and a blind test of what the method can and can't recover.

## Next steps
1. Gemma: add a preset once a Gemma model is available locally, after checking that its vocab ids follow merge order.
2. A null baseline for the similarity heatmap: how alike are two tokenizers trained on different English corpora by chance?
3. Write up the frequency-baseline experiment: do findings survive swapping `wordfreq` for Google Books Ngram or BNC frequencies?

## Ideas
- **More local models** (Gemma, others via Ollama). Status: in progress
- **More probe sets** (multilingual, legal, medical, scientific) with coverage shown in the chart. Status: idea
- **Baseline robustness**: rerun drift against other English frequency lists. Status: in progress

## Done
- 2026-12-06 `vocab_overlap.py`: token-by-token check for reused tokenizers (Hugging Face, Ollama, tiktoken)
- 2026-12-06 `benchmarks.py`: summary table, probe-score chart and similarity heatmap across 11 tokenizers
- 2026-12-06 Qwen and Inkling fingerprints from local Ollama models
- 2026-12-06 README led by the method's limits and the reuse check, with detail in `docs/`
