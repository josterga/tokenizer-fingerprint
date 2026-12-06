# Roadmap

## Current progress
<!-- updated 2026-12-06 on portfolio-readme -->
Local Ollama models supported (`qwen`, `inkling`) with results in the README. README reworked for the portfolio (question, findings, drift figure via `make_figure.py`) on `portfolio-readme`, which builds on the unpushed `ctok-fingerprint` work. Nothing published yet.

## Next steps
1. Decide what goes public: push `ctok-fingerprint` + `portfolio-readme` to `main`, or trim first.
2. Write up or drop the untracked `freq_baseline_*` experiment (drift agrees at Spearman ρ 0.83 to 0.87 across Google Ngram and BNC baselines).
3. Gemma: not installed locally; `ollama pull` a Gemma model and check that its vocab ids follow merge order before adding a preset.

## Ideas
- **Run on the models used locally**: Qwen 3.6/4 and Inkling 2 mini done via `ollama_tokenizer.py`. Gemma pending (not installed). Status: in progress
- **More probe sets** (multilingual, legal, medical, scientific) and per-probe coverage shown in the chart. Status: idea
- **Baseline robustness write-up** (`freq_baseline_*` scripts): do findings survive swapping wordfreq for other English frequency lists? Status: in progress

## Done
- 2026-12-06 `benchmarks.py`: summary table, probe-score chart and similarity heatmap across 11 tokenizers
- 2026-12-06 Qwen and Inkling fingerprints from local Ollama models (Qwen: code-heavy; Inkling: Romance-language and data-science)
- 2026-12-06 Portfolio README with findings summary and BERT drift figure
