# Claude: a presence-only approximation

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

[`BLIND_TEST.md`](../BLIND_TEST.md)'s protocol doesn't apply here: it validates `fingerprint.py` by training a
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
