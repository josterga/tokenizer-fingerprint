# tokenizer-fingerprint

A hands-on, qualitative take on [Data Mixture Inference: What do BPE
Tokenizers Reveal about their Training Data?](https://arxiv.org/pdf/2407.16607)
(Hayase et al., NeurIPS 2024). A BPE tokenizer learns words in the order its
training corpus needed them, so its vocabulary is a frozen record of that
corpus. The paper solves for mixture proportions from the full merge list.
This tool does something cruder and easier to read: it ranks each word by how
far its learning order departs from ordinary English frequency, and shows the
extremes.

That is close to restating how BPE works, so the interesting questions are
where it stops being obvious: does it hold up when you don't know the answer,
can it say *how much*, and is the tokenizer you're reading even the model's
own?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/bert_drift_dark.svg">
  <img alt="Scatter of BERT's vocabulary: merge rank against English frequency rank. Most words sit near the diagonal. Novel-style verbs (glanced, sighed, nodded) and Wikipedia geography terms (prefecture, commune) sit far above it; everyday web words (smartphone, congratulations, hilarious, stats) sit far below it." src="figures/bert_drift.svg" width="760">
</picture>

## What it shows

- **Presence survives a blind test; proportions don't.** On tokenizers
  trained from scratch on a sealed, randomized corpus mix, the drift lists
  named all 3 hidden sources correctly. Estimating their proportions was
  unreliable (2 clean wins in 5 trials), and sources differing only by era
  weren't separable. A small, informal sample: [BLIND_TEST.md](BLIND_TEST.md).
- **Many models don't have their own tokenizer.** `vocab_overlap.py`
  compares vocabularies token by token. CodeGen is GPT-2's tokenizer
  (50,257 of 50,257 tokens at identical ids), so its fingerprint says nothing
  about code training. DistilBERT is BERT's; Qwen 3.6 and Qwen 4 share one.
  RoBERTa has all of GPT-2's tokens, renumbered. Inkling 2 mini matches
  OpenAI's `o200k_base` in size (about 200k tokens) but shares only 40% of
  its tokens and 257 ids: a different tokenizer. Check this before reading
  any fingerprint as evidence about a model.
- **Known sources come back, as they should.** BERT learned `glanced`,
  `sighed` and `nodded` early (BookCorpus) and `prefecture`, `commune`
  (Wikipedia). This is the expected sanity check, not a discovery.
- **Unpublished corpora give a plausible read.** Qwen's top words are
  programming terms (`undefined`, `padding`, `django`, `lambda`); Inkling's
  are Romance-language and data-science words (`faire`, `mundo`, `pandas`).
  Presence only, and untestable against ground truth.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/bench_similarity_dark.svg">
  <img alt="Heatmap of pairwise merge-order similarity across 11 tokenizers. BERT, DistilBERT and ALBERT form one block (0.98 to 1.00); GPT-2 and CodeGen are identical (1.00) and close to Qwen (0.92); CodeParrot is least like the rest (0.27 to 0.60)." src="figures/bench_similarity.svg" width="640">
</picture>

## Limits

- It can tell *what* a corpus leaned on, not *how much*. That question
  needs the paper's method.
- The baseline is `wordfreq`'s English blend, which leans toward web, social
  and subtitle text. Every tokenizer looks low on casual web words partly
  because of the baseline, not the model.
- Word fragments leak into the top lists: `doesn` (from `doesn't`), `sever`,
  `franc`. Read the lists, don't count them.
- Similarity scores have no null baseline, and results only cover words
  that clear the frequency filter (5+ letters, Zipf above 3).
- It needs the tokenizer file, so closed API models are out of reach
  directly.
  [iSimplifyMe/tokenizer-fingerprint](https://github.com/iSimplifyMe/tokenizer-fingerprint)
  fills that gap: it matches a closed model to a known open vocabulary
  using only the token counts its API reports, and that vocabulary can
  then be read here.

More detail: [per-tokenizer results](docs/results.md) ·
[benchmarks across 11 tokenizers](docs/benchmarks.md) ·
[a presence-only approximation for Claude](docs/claude.md) ·
[blind test protocol and results](BLIND_TEST.md)

## How it works

1. Keep vocabulary tokens that are real words: alphabetic, at least
   `--min-len` letters, and above `--min-zipf` in `wordfreq`.
2. Rank that word list two ways: by token id (BPE assigns ids in merge
   order, so a low id means the corpus needed the word early) and by English
   frequency.
3. **Drift = frequency rank − merge rank.** Large positive drift: learned
   early despite being rare in English, so overrepresented in the training
   corpus. Large negative drift: common in English but learned late.
4. Read the extremes. `--outliers <file>` looks up the same drift for the
   words of any text.

## Setup and usage

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install transformers wordfreq torch
pip install tokenizers          # only for the blind test (training tokenizers)
```

```sh
python fingerprint.py bert --top 20                 # one tokenizer
python fingerprint.py gpt2 --other whisper          # two side by side
python fingerprint.py bert --outliers draft.md      # drift of a text's words
python vocab_overlap.py gpt2 codegen                # same tokenizer?
python vocab_overlap.py inkling tiktoken:o200k_base
python benchmarks.py                                # table + charts, all tokenizers
python make_figure.py bert --over glanced sighed nodded prefecture commune \
    --under smartphone congratulations hilarious stats
```

`--min-zipf 3 --min-len 5` are the defaults. Lower thresholds let BPE
substrings (`differe`, `somet`) through, because `wordfreq` gives almost any
string a small nonzero score.

## Adding tokenizers

A `PRESETS` entry in `fingerprint.py` needs a source and the tokenizer's
word-boundary style:

| style | marker | tokenizers |
|---|---|---|
| `prefix_g` | `Ġword` | GPT-2, RoBERTa, Whisper, Qwen, Inkling |
| `prefix_u` | `▁word` (SentencePiece) | T5, Llama, Mistral, ALBERT |
| `suffix_w` | `word</w>` | CLIP |
| `bare` | `##continuation` (WordPiece) | BERT, DistilBERT |

Sources: `"model"` for a Hugging Face id (`llama` and `mistral` are gated:
`huggingface-cli login` with granted access first), `"path"` for a local
`tokenizer.json`, or `"ollama"` for a local Ollama model. Ollama presets list
model names without tags (`["qwen3.6", "qwen4"]`); the first installed tag of
the first installed model is used, since quantizations share a tokenizer.
Ollama's layered model format bundles the model's `tokenizer.json`, so
nothing is downloaded; set `OLLAMA_MODELS` if models live outside
`~/.ollama/models`. Single-file GGUF models aren't supported.

## Pinned ladders

`ladders/*.json` hold each tokenizer's filtered word list at the default
settings, checked in so every result here reproduces without downloading
models or installing Ollama, and independent of `transformers` or
`wordfreq` version drift. `--refresh` rebuilds them.

Built with Claude Code. Also loosely related: glitch-token research (e.g.
["SolidGoldMagikarp"](https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation),
Rumbelow & Watkins).
