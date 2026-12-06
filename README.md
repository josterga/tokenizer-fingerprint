# tokenizer-fingerprint

**What does a tokenizer's vocabulary reveal about the data it was trained
on?** A BPE tokenizer learns words in the order its training corpus needed
them. Compare that order against how common each word is in general
English, and the mismatches point at what the corpus was made of, with no
access to the corpus itself.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/bert_drift_dark.svg">
  <img alt="Scatter of BERT's vocabulary: merge rank against English frequency rank. Most words sit near the diagonal. Novel-style verbs (glanced, sighed, nodded) and Wikipedia geography terms (prefecture, commune) sit far above it; everyday web words (smartphone, congratulations, hilarious, stats) sit far below it." src="figures/bert_drift.svg" width="760">
</picture>

- **It recovers known training sources.** BERT learned `glanced`, `sighed`
  and `nodded` far earlier than their rarity in English predicts. That is
  BookCorpus (unpublished novels), one of BERT's two documented sources.
  `prefecture` and `commune` fit the other, Wikipedia. Whisper and T5 show
  French and Spanish leaking into English-vocabulary tokenizers.
- **It reads models whose corpora are unpublished.** Run on local Ollama
  models, Qwen's vocabulary is dominated by programming terms (`undefined`,
  `padding`, `django`, `lambda`), and Inkling's by Romance-language and
  data-science words (`faire`, `mundo`, `pandas`, `dataset`).
- **It holds up blind, for presence only.** On tokenizers trained from
  scratch on a sealed, randomized corpus mix, the drift lists named all 3
  hidden sources correctly. Estimating their proportions was unreliable
  (2 clean wins in 5 trials), and sources that differ only by era were not
  separable. A small, informal sample; see
  [Validating the technique blind](#validating-the-technique-blind).
- **It extends partway to Claude.** Claude's tokenizer is unpublished and
  isn't BPE, so `ctok_fingerprint.py` gives a presence-only approximation.

`fingerprint.py` is the tool; `benchmarks.py` compares all tokenizers
(see [Benchmarks](#benchmarks-every-tokenizer-side-by-side)); `BLIND_TEST.md` is the validation protocol
and its results. Regenerate the figure with
`python make_figure.py bert --over glanced sighed nodded prefecture commune --under smartphone congratulations hilarious stats`.

Built with Claude Code. Inspired by [Data Mixture
Inference: What do BPE Tokenizers Reveal about their Training
Data?](https://arxiv.org/pdf/2407.16607) (Hayase et al., NeurIPS 2024).

Also loosely related: glitch-token research (e.g.
["SolidGoldMagikarp"](https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation),
Rumbelow & Watkins)

## Why this works

A BPE tokenizer's vocabulary is built by repeatedly merging the most
frequent symbol pair *in its training corpus*, in order. That means each
token's native vocab id is a frozen record of how early BPE needed it.
Compare that "merge order" against a general-purpose English frequency
ranking ([wordfreq](https://github.com/rspeer/wordfreq)), and the gap
between the two reveals words the training corpus leaned on more (or less)
than general English does.

## How it works

1. **Filter the vocab down to real words.** Raw BPE vocab is full of subword
   fragments and punctuation-glued junk (`differe`, `##ing`, `Ġthe`) —
   comparing frequency signal only makes sense on things that are actually
   words, so tokens are kept only if they're alphabetic, at least
   `--min-len` characters, and clear a `wordfreq` plausibility check.

2. **Rank that word list two ways.** *Merge order* is just the tokens'
   native vocab ids — BPE assigns ids in the order it merged pairs during
   training, so a low id means the training corpus needed that word early.
   *Freq order* is the same words re-sorted by general-English `wordfreq`
   score, i.e. the ranking you'd expect if the tokenizer had trained on
   "average" English instead.

3. **Compute drift = freq_rank − merge_rank for each word.** This is the
   actual comparison: how far out of step is a word's "training-corpus
   urgency" rank from its "general English commonness" rank? A big positive
   drift means BPE learned the word suspiciously early for how rare it is
   in general English — it's overrepresented in the tokenizer's own
   training corpus. A big negative drift is the opposite: a common English
   word BPE didn't bother with until late, i.e. underrepresented.

4. **Sort by drift and look at the extremes.** The middle of the
   distribution is just "words learned in roughly the order you'd expect,"
   which isn't interesting — the training-corpus signal lives in the tails.

5. **`--outliers` reuses the same per-word drift map on a text file instead
   of the whole vocab.** Drift is a property of the tokenizer, not the
   input text, so once it's computed it can be looked up for any text to
   see which of *that text's* words are least (or most) "native" to the
   tokenizer's training corpus.

6. **Ladders are cached to `ladders/*.json`.** Building one requires
   `transformers`/`wordfreq` and, the first time, a model download —
   caching means results stay reproducible across machines without
   re-fetching every run.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install transformers wordfreq torch

# only needed for the blind-test pipeline (see BLIND_TEST.md) --
# training your own tokenizer from scratch on a chosen corpus
pip install tokenizers
```

## Usage

```sh
# fingerprint one tokenizer
python fingerprint.py bert --min-zipf 3 --min-len 5 --top 20

# fingerprint two, side by side
python fingerprint.py gpt2 --other whisper --min-zipf 3 --min-len 5

# check which words in an actual text sample are least "native" to a
# tokenizer's own training corpus
python fingerprint.py bert --outliers draft.md --top 10
```

`--min-zipf 3 --min-len 5` (the defaults) matter: lower thresholds let
short BPE *substrings* through (`differe`, `somet`) since `wordfreq` gives
near-zero but nonzero scores to almost any string that appears anywhere in
its corpus, including typos and word fragments — not what you want when
looking for real vocabulary signal.

## Results

**`bert`** (trained on Wikipedia + BookCorpus):

```
=== bert: overrepresented in training corpus ===
  glanced   sighed   nodded   leaned   frowned   whispered   shrugged   chuckled
```

That cluster of dialogue-tag verbs is BookCorpus (unpublished novels)
showing through — one of BERT's two documented training sources, recovered
here with no access to the actual training data.

**`whisper`** (trained on multilingual internet audio + transcripts):

```
=== whisper: overrepresented in training corpus ===
  faire   mundo   monde   ...alongside auf, sie (German) at looser filters
```

`faire`/`monde`/`temps` (French), `mundo` (Spanish) — genuine multilingual
leakage into an English-vocab tokenizer, consistent with Whisper's
documented multilingual training. Same pattern shows up in `t5` (`faire`,
`seine`, `monde`, `temps` — French, despite C4 being marketed as an
English corpus).

Notably, this finding is English-only: `faire` clears the default
`--min-zipf 3` cutoff on a score of 3.14 in `wordfreq`'s "en" set — real
signal (French leaking into "general English" web text), but a thin margin.
Raise the threshold to 3.2 and the finding breaks: `faire` drops below the
cutoff and disappears from the list entirely, along with the rest of the
French/Spanish words above.

**`gpt2`** (trained on WebText, curated external articles linked from Reddit):

```
=== gpt2: overrepresented in training corpus ===
  harass   spokeswoman   infect   bytes   subsection   marketable
```

News/tech-article register — plausible for WebText's curated-links
character, though noisier and less immediately obvious than the BERT and
multilingual findings above. Note this list, not the "underrepresented"
one: the underrepresented list (`didnt`, `fuckin`, `congratulations`,
`grandma`) looks tempting as a Reddit-slang finding at first glance, but
it means the *opposite* — those words are common in `wordfreq`'s general
baseline (which itself blends in Reddit comments, Twitter, and movie
subtitles) but comparatively *rare* in GPT-2's own curated corpus. Getting
this direction backwards was a real mistake made while building this
tool — worth flagging since it's an easy one to make.

**`qwen`** (Qwen 3.6 and Qwen 4, which ship an identical tokenizer; the
training corpus is not published):

```
=== qwen: overrepresented in training corpus ===
  undefined   unsigned   padding   headers   cursor   django   permissions
  dataset   inline   redirect   runtime   selector   schema   lambda   timeout
```

Almost the whole top of the list is programming vocabulary, learned within
the first ~2,500 words, which points to a code-heavy pretraining mix.

**`inkling`** (Inkling 2 mini; training corpus not published):

```
=== inkling: overrepresented in training corpus ===
  faire   valor   mundo   contra   nacional   della   dataset   brasil
  saber   pandas   infer   neuro   centro   monde
=== inkling: underrepresented in training corpus ===
  funny   crazy   nobody   wedding   literally   weird   stadium   troops
```

Romance-language words (French, Spanish, Portuguese, Italian) and
data-science terms were learned early; everyday conversation, sports and
news vocabulary came late. Only 6,792 English words clear the filters,
against 16,699 for Qwen, so English is a smaller share of the vocabulary.
Its size (199,998 tokens) and split pattern resemble OpenAI's `o200k_base`,
but it is a different tokenizer: 79,698 tokens are shared and 257 sit at
the same id. Its merge list has several split paths per token, but 99.95%
of tokens can be built from two lower-id tokens, so id order is still a
valid merge order.

Run `--outliers <file>` on any text sample and you get the same signal
applied to a passage instead of the whole vocabulary — e.g. a piece of
narrative fiction checked against `bert` will surface exactly the
`glanced`/`sighed`-style verbs above as its most "native" words, while an
encyclopedic paragraph won't.

```
$ python fingerprint.py bert --outliers narrative.txt --top 5
=== bert: text words most OVERrepresented in its training corpus ===
  glanced   sighed   nodded   leaned   frowned

$ python fingerprint.py bert --outliers encyclopedic.txt --top 5
=== bert: text words most OVERrepresented in its training corpus ===
  membrane   occurs   mitochondrial   organism   signaling
```

Same tokenizer, same fingerprint — different text, different overlap.
The narrative sample (dialogue-tag verbs: *glanced, sighed, nodded,
leaned, frowned...*) lines up with BookCorpus; the encyclopedic one
(*membrane, mitochondrial, organism...*) barely registers against it —
no dialogue-tag words appear at all, because that register isn't what
BERT's training corpus over-learned.

## Benchmarks: every tokenizer side by side

`python benchmarks.py` scores every cached tokenizer the same way, from the
pinned ladders, and redraws the charts below. **English alignment** is the
Spearman correlation between merge order and English frequency order (1.0:
learned exactly as often as English uses the words). The four **probe**
columns are fixed word sets, chosen before looking at any results (listed
in `benchmarks.py`): the mean drift of the set's words, as a percentage of
the word list. +50 means those words were learned, on average, half the
list earlier than English frequency predicts.

| Tokenizer | Words | English alignment | Code | Fiction | Encyclopedic | Casual web | Top overrepresented |
|---|---:|---:|---:|---:|---:|---:|---|
| BERT | 16,921 | 0.84 | -8 | +66 | +17 | -27 | doesn, glanced, sighed, nodded, terminus |
| DistilBERT | 16,921 | 0.84 | -8 | +66 | +17 | -27 | doesn, glanced, sighed, nodded, terminus |
| ALBERT | 15,841 | 0.85 | -4 | +65 | +17 | -23 | glanced, doesn, sighed, neuro, nodded |
| RoBERTa | 17,074 | 0.84 | -9 | -4 | -6 | -29 | doesn, spokeswoman, kavanaugh, rewritten, pyongyang |
| GPT-2 | 17,074 | 0.89 | +35 | +30 | -7 | -16 | sever, doesn, franc, neuro, georg |
| Whisper | 12,979 | 0.83 | +33 | -14 | -14 | -5 | doesn, sever, faire, mundo, brill |
| T5 | 9,435 | 0.84 | +16 | n/a | -8 | -23 | doesn, faire, seine, monde, temps |
| CodeParrot | 3,354 | 0.32 | +68 | n/a | -43 | -55 | django, tensor, lambda, headers, prefix |
| CodeGen | 17,074 | 0.89 | +35 | +30 | -7 | -16 | sever, doesn, franc, neuro, georg |
| Qwen 3.6/4 | 16,699 | 0.84 | +59 | +19 | -9 | -18 | undefined, sever, unsigned, doesn, padding |
| Inkling 2 mini | 6,792 | 0.54 | +59 | -12 | -16 | -77 | faire, valor, mundo, contra, nacional |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/bench_probes_dark.svg">
  <img alt="Probe scores per tokenizer for code, fiction, encyclopedic and casual web word sets. BERT, DistilBERT and ALBERT score about +65 on fiction. CodeParrot, Qwen and Inkling score +59 to +68 on code. Every tokenizer scores below zero on casual web words, Inkling lowest at -77." src="figures/bench_probes.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/bench_similarity_dark.svg">
  <img alt="Heatmap of pairwise merge-order similarity. BERT, DistilBERT and ALBERT form one block (0.98 to 1.00); GPT-2 and CodeGen are identical (1.00) and close to Qwen (0.92); CodeParrot is least like the rest (0.27 to 0.60)." src="figures/bench_similarity.svg" width="640">
</picture>

What the comparison shows:

- **Shared tokenizers show up as identical rows.** DistilBERT reuses
  BERT's tokenizer and CodeGen reuses GPT-2's, so their scores match
  exactly and their similarity is 1.00.
- **Training mix shows up as probe scores.** The BERT family is the only
  one strongly positive on fiction (BookCorpus) and encyclopedic words
  (Wikipedia). Code-trained tokenizers (CodeParrot, Qwen, Inkling) score
  highest on code. Every tokenizer is negative on casual web words, which
  partly reflects `wordfreq`'s own lean toward social and subtitle text.
- **Qwen's learning order is closest to GPT-2's** (0.92), more than to any
  other tokenizer here. Inkling is far from all of them (0.47 to 0.70) and
  from plain English (alignment 0.54), consistent with a mostly
  non-English or code-heavy corpus.

Caveats: a probe score only counts words that clear the filters, so
coverage varies (T5 and CodeParrot have no fiction words; the script
prints coverage per tokenizer). `doesn` tops several lists for a mechanical reason:
tokenizers split `doesn't` into `doesn` + `'t` and learn `doesn` early,
while `wordfreq` counts `doesn't` as one word (Zipf 5.5) and rates `doesn`
alone as rare (3.2). RoBERTa uses GPT-2's vocabulary but renumbers it, so its ids
are probably ordered by token frequency in its own corpus rather than by
merge order; its column reads as a corpus signal (2018 news: `kavanaugh`,
`pyongyang`) but isn't strictly comparable to the others.

## Adding tokenizers

`PRESETS` needs a HuggingFace model id and which word-boundary marker
style the tokenizer uses — four styles cover most tokenizers in use:

| style       | marker              | tokenizers                          |
|-------------|----------------------|--------------------------------------|
| `prefix_g`  | `Ġword`              | GPT-2, RoBERTa, Whisper              |
| `prefix_u`  | `▁word` (SentencePiece) | T5, Llama, Mistral, ALBERT — most modern LLMs |
| `suffix_w`  | `word</w>`           | CLIP                                 |
| `bare`      | `##continuation`     | BERT, DistilBERT (WordPiece)         |

Included out of the box: `gpt2`, `clip`, `whisper`, `bert`, `roberta`,
`distilbert`, `t5`, `albert`, `llama` and `mistral` (gated on
Hugging Face — run `huggingface-cli login` with granted access first),
plus `qwen` and `inkling` from local Ollama models (below).
Any other HF tokenizer just needs its style identified by inspecting a
few sample tokens from `tokenizer.get_vocab()`.

**Local Ollama models.** A preset with an `"ollama"` key instead of
`"model"` reads the `tokenizer.json` that Ollama's layered model format
bundles with the weights (`ollama_tokenizer.py`), so nothing is downloaded.
`qwen` (`qwen3.6:35b-a3b`) and `inkling` (`inkling-2-mini:26b-a5b-nvfp4`)
are set up this way; `ollama pull` the model first, or set `OLLAMA_MODELS`
if models live outside `~/.ollama/models`. Their ladders are pinned in
`ladders/`, so the results above reproduce without the models installed.
Single-file GGUF models don't include a `tokenizer.json` layer and aren't
supported.

## Validating the technique blind

Every example above is checked against a tokenizer whose training corpus is
already public knowledge — that's confirmation bias, not proof the technique
works. `BLIND_TEST.md` covers a DIY protocol to test it properly: train a
from-scratch tokenizer on a corpus mix that's randomly chosen and sealed from
you, predict its composition from `fingerprint.py`'s output alone, then reveal
the recipe and score yourself.

Running that protocol several times over: **detecting *what* registers are
present in a corpus holds up well; estimating *how much* of each is present
does not.** Word-count density in the drift list tracks actual mixing ratio
only when the competing sources differ a lot in how much distinctive
vocabulary they naturally contain per page — it breaks down between a
lexically sparse source and a lexically dense one, regardless of their
actual proportions. See `BLIND_TEST.md`'s results section for the trial-by-
trial detail. Worth noting this actually matches the tool's own framing
above ("which words... over/under-learned") — the technique was always
about *what*, not *how much*; the "how much" question belongs to the
calibrated quantitative method this tool is explicitly not trying to be.

## Claude: a presence-only approximation

Anthropic doesn't publish Claude's tokenizer, so there's no `AutoTokenizer.from_pretrained`
path and no native vocab ids to use as a merge-order proxy. That gap isn't just Anthropic
withholding an artifact — Sander Land's ["On the Biology of Claude's Tokenizer"](https://sander.ai/2025/on-the-biology-of-claudes-tokenizer)
(the research behind `ctok`) shows Claude's tokenizer isn't BPE at all: Korean 최 tokenizes
as a single piece despite its UTF-8 components never appearing as tokens anywhere else in
the vocab, which is impossible under BPE's merge-decomposition requirement (a multi-byte
piece can only exist if BPE built it up from byte/character pieces that are themselves in
the vocab). The likely mechanism is closer to a MinGram/PathPiece-style minimum-piece
scheme. So there's no merge sequence to reconstruct here even in principle — not merely an
unpublished one.

`ctok_fingerprint.py` gets as close as that structural gap allows, using
[ctok](https://github.com/sanderland/ctok) — a from-scratch reconstruction of Claude's token
*counts* via calibrated probes against the real API. ctok proves piece membership (does this
cost exactly one token?), not merge order, so this is a different, weaker measurement than
`fingerprint.py`'s rank-drift: for each wordfreq candidate, whether it round-trips as a single
token or fragments, sorted by frequency instead of ranked by drift. Rare words that still earn
a single token, and common words that still fragment, are the two ends worth reading.

The two ends aren't equally strong evidence, though. Land's article puts Claude's reconstructed
vocabulary at roughly 15-20k pieces (the `pieces_v4_7.json` data behind `ctok` measures 15,240) —
far smaller than GPT-2's ~50k. A vocabulary that size structurally cannot lexicalize every common
inflected form regardless of what the training corpus emphasized, so the "common words that still
fragment" list (`thing`, `getting`, `looking`, `everything`, ...) is confounded by plain
morphology: a compositional vocab has to spend its limited single-token budget on some forms and
not others, independent of any training-corpus signal. The "rare word that still got a dedicated
token" list doesn't have this problem — earning a slot despite being rare is the interesting
direction either way — so it's the more trustworthy half of `ctok_fingerprint.py`'s output.

`BLIND_TEST.md`'s protocol doesn't apply here: it validates `fingerprint.py` by training a
from-scratch tokenizer on a sealed, known corpus mix and checking the prediction against the
reveal. Claude's tokenizer is neither trainable by us nor paired with a disclosed corpus, so
there's no sealed recipe to predict. The check available for the Claude path instead is the
cross-validation against `codeparrot` below — an independently-trained tokenizer with known
provenance, corroborating the reading rather than proving it against ground truth.

```sh
# ctok requires Python >= 3.12; separate venv from the rest of this repo
python3.12 -m venv .venv-ctok
source .venv-ctok/bin/activate
pip install ctok wordfreq

python ctok_fingerprint.py --version 4.7 --top 20

# lowering --min-zipf below the default 3.0 picks up more genuine coding terms
# (config, const, append, param, async) but also lets foreign words through --
# wordfreq scores them near-zero-but-nonzero in English (chateau, universite,
# francais, espanola, ecole). --dict-only filters those out via a system
# dictionary, same as fingerprint.py's --dict-only:
python ctok_fingerprint.py --version 4.7 --min-zipf 2.5 --dict-only --top 20
```

Run against Claude 4.7's vocabulary, the "rare word, still single-token" list comes back as a
clean software-engineering register: `github`, `override`, `login`, `router`, `query`,
`template`, `props`, `username`, `python`, `render`, `token`, `module` — plausible given
Claude's known coding-heavy training emphasis, and recovered with no access to the actual
training data or vocabulary ordering, only ctok's public single-token witnesses.

That coding-register finding is worth cross-checking against a tokenizer where the *real*
rank-drift technique applies, since presence-only signal is weaker evidence. `codeparrot`
(added to `PRESETS`) is a from-scratch 32,768-token BPE vocab trained purely on GitHub Python,
with no inherited vocabulary from another model:

```sh
python fingerprint.py codeparrot --min-zipf 3 --min-len 5 --top 25
```

Its overrepresented list — `django`, `tensor`, `lambda`, `headers`, `timeout`, `bytes`,
`schema`, `decode`, `dataset`, `plugin`, `metadata`, `wrapper`, `subclass` — is a stronger,
cleaner version of the same software-engineering register ctok surfaced for Claude, and shares
`django` directly with it. That agreement, from an *independently trained*, ground-truth-known
tokenizer, is reasonable support for reading Claude's cluster as real training-corpus signal
rather than an artifact of ctok's reconstruction method.

`codegen` (`Salesforce/codegen-350M-mono`) was also added to `PRESETS` as a tempting second
code-trained comparison, but it's a trap worth flagging: its vocab is byte-for-byte GPT-2's
(same 50,257 (token, id) pairs, plus 38 extra ids) — Salesforce fine-tuned on code without
retraining the tokenizer. Its fingerprint just re-recovers GPT-2's WebText signal
(`harass`/`spokeswoman`/`marketable`, already documented above), not anything about code
training. Worth checking a candidate tokenizer's vocab for exact overlap with a known base
model before trusting its fingerprint as independent evidence.

## Pinned ladders

`ladders/*.json` are checked into this repo at `min-len=5, min-zipf=3`
(the config used for the results above). `build_ladder()` caches to a
`ladders/` directory next to `fingerprint.py`, so as long as these files
stay in the repo, results are reproducible across machines and over time —
independent of `transformers`/`wordfreq` version drift or a stray
`--refresh`.
