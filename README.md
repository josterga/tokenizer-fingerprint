# fingerprint.py

Recover a tokenizer's training-corpus signature from its own vocabulary —
no access to the training data required.

## Why this works

A BPE tokenizer's vocabulary is built by repeatedly merging the most
frequent symbol pair *in its training corpus*, in order. That means each
token's native vocab id is a frozen record of how early BPE needed it.
Compare that "merge order" against a general-purpose English frequency
ranking ([wordfreq](https://github.com/rspeer/wordfreq)), and the gap
between the two reveals words the training corpus leaned on more (or less)
than general English does.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install transformers wordfreq torch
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

Run `--outliers <file>` on any text sample and you get the same signal
applied to a passage instead of the whole vocabulary — e.g. a piece of
narrative fiction checked against `bert` will surface exactly the
`glanced`/`sighed`-style verbs above as its most "native" words, while an
encyclopedic paragraph won't.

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
`distilbert`, `t5`, `albert`, plus `llama` and `mistral` (gated on
Hugging Face — run `huggingface-cli login` with granted access first).
Any other HF tokenizer just needs its style identified by inspecting a
few sample tokens from `tokenizer.get_vocab()`.

## What this is / isn't

This is a from-scratch, unsupervised, **qualitative** technique — it can
tell you "this word looks anomalous," not "this corpus was X% language Y."
For the calibrated, quantitative version — training-data mixture
*percentages*, solved via a linear program over labeled reference corpora
— see [Data Mixture Inference: What do BPE Tokenizers Reveal about their
Training Data?](https://arxiv.org/pdf/2407.16607) (Hayase et al.), which
formalizes reading training-corpus composition directly off a BPE merge
list, using the actual sequence of merge *operations* rather than just
final vocab-id order. That paper confirmed known facts about GPT-4o,
Mistral NeMo, and Llama 3's language mix, and produced new estimates for
GPT-3.5/Claude's tokenizers being predominantly code-focused (~60%).

This tool is the cheap, no-setup version of the same underlying idea:
"a tokenizer's vocabulary is a frozen fingerprint of its training corpus."
Good for a fast smell test on any public tokenizer; not a substitute for
that paper's calibrated method if you need a defensible number.

Related to (but distinct from) glitch-token research (e.g.
["SolidGoldMagikarp"](https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation),
Rumbelow & Watkins), which finds training-data artifacts in tokenizer
vocabularies via embedding-space anomalies rather than merge-order drift.

## Pinned ladders

`ladders/*.json` are checked into this repo at `min-len=5, min-zipf=3`
(the config used for the results above). `build_ladder()` caches to a
`ladders/` directory next to `fingerprint.py`, so as long as these files
stay in the repo, results are reproducible across machines and over time —
independent of `transformers`/`wordfreq` version drift or a stray
`--refresh`.
