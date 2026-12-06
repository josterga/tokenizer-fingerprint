# Roadmap

## Current progress
<!-- updated 2026-12-06 on portfolio-readme @ 496d4c8 -->
README reworked for the portfolio (question, findings, drift figure via `make_figure.py`) on `portfolio-readme`, which builds on the unpushed `ctok-fingerprint` work. Nothing published yet.

## Next steps
1. Decide what goes public: push `ctok-fingerprint` + `portfolio-readme` to `main`, or trim first.
2. Write up or drop the untracked `freq_baseline_*` experiment (drift agrees at Spearman ρ 0.83 to 0.87 across Google Ngram and BNC baselines).
3. Add the local models below.

## Ideas
- **Run on the models used locally: Qwen, Gemma, Inkling**: add `PRESETS` entries (HF model id + boundary style, see README "Adding tokenizers"). Qwen uses byte-level BPE (likely `prefix_g`), Gemma uses SentencePiece (likely `prefix_u`); confirm each by inspecting sample tokens. Check whether Gemma's vocab ids follow merge order, since the technique depends on it. Inkling's tokenizer type is unknown. Status: idea
- **Baseline robustness write-up** (`freq_baseline_*` scripts): do findings survive swapping wordfreq for other English frequency lists? Status: in progress

## Done
- 2026-12-06 Portfolio README with findings summary and BERT drift figure
