# fingerprint.py

**BPE tokenizer merge order fingerprint.** Recover a tokenizer's
training-corpus signature from its own vocabulary.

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

This finding is more fragile than it looks: these words clear the default
`--min-zipf 3` cutoff on nothing but incidental English-corpus contamination
(`faire` scores 3.14 in `wordfreq`'s "en" set) — bump the threshold to 3.2
and they drop out. The obvious-looking fix, checking each word's *own*
language too (`--langs en,fr,de,...`), makes it worse, not better: wordfreq's
non-English corpora have the same short-substring noise problem `--min-zipf`
exists to filter, so widening the language set mostly multiplies chances for
BPE stem fragments to sneak past on *some* language's score. Tested against
`gpt2` — its real finding (`harass`, `spokeswoman`, `marketable`) got buried
under `techn`/`impro`/`respons`-style noise once `--langs` opened up, and
raising `--min-zipf` to compensate pulled real signal down with it, since
plenty of the noise (`commun`, `contro`, `extrem`) are shared Latin/Germanic
roots that score respectably in several languages at once. No clean fix
found yet — `--langs` exists as an opt-in experiment (see the `LANGS` comment
in `fingerprint.py`), but English-only is the default for a reason.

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

## Pinned ladders

`ladders/*.json` are checked into this repo at `min-len=5, min-zipf=3`
(the config used for the results above). `build_ladder()` caches to a
`ladders/` directory next to `fingerprint.py`, so as long as these files
stay in the repo, results are reproducible across machines and over time —
independent of `transformers`/`wordfreq` version drift or a stray
`--refresh`.
