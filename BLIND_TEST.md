# Blind validation of the fingerprint technique

The examples in the README (BERT/BookCorpus, GPT-2/WebText, T5/C4, Whisper's
multilingual leakage) all check `fingerprint.py`'s output against training corpora
that are already public knowledge. That's confirmation bias, not validation — the
"finding" is only recognizable as correct because the answer was known going in.

This protocol removes that: a script mixes several distinct, public-domain corpora
in a **randomized ratio that's sealed from you**, trains a from-scratch tokenizer on
the mix, and you predict the composition from `fingerprint.py`'s drift output alone,
before revealing the recipe.

## 1. Sanity check (non-blind)

Confirm the pipeline actually works before trusting it on a blind mix — train on one
pool alone and check the fingerprint surfaces its obvious vocabulary:

```
python make_corpus.py --single seafaring
python train_tokenizer.py corpus/blind_corpus.txt local_tokenizers/seafaring
python fingerprint.py seafaring --local local_tokenizers/seafaring/tokenizer.json \
    --min-zipf 3 --min-len 5 --top 20
```

You should see nautical vocabulary (ship, sea, captain, island, ...) skew toward
"overrepresented." If it doesn't, something's wrong with the pipeline — fix that
before running the blind version.

## 2. Blind run

```
python make_corpus.py                     # picks 2-4 pools + random ratio, seals the recipe
python train_tokenizer.py corpus/blind_corpus.txt local_tokenizers/blindcorpus
python fingerprint.py blindcorpus --local local_tokenizers/blindcorpus/tokenizer.json \
    --min-zipf 3 --min-len 5 --top 30
```

`corpus/recipe.sealed.json` now exists but is gitignored and **you should not open
it yet**.

## 3. Predict, then reveal

Look at the overrepresented/underrepresented word lists and write down which
registers you think are present (gothic horror? children's stories? philosophy?
seafaring? manners/romance? science?) and roughly in what proportion — before
opening the recipe.

Then:

```
cat corpus/recipe.sealed.json
```

Score your prediction against the actual pools and weights. This is the real test:
whether the technique's drift signal is legible *without* already knowing the
answer, not whether it's legible to someone who does.

## 4. Ratio tracking (optional, harder variant)

Step 2 only tests whether the technique can detect *which* registers are
present. It says nothing about whether drift reflects *how much* of the
corpus each one made up — that's a separate, unvalidated claim. `--pools`
tests it: you name the pools (not secret, you typed them), but the mixing
**ratio** is still randomized and sealed.

```
python make_corpus.py --pools seafaring,science,gothic_horror
python train_tokenizer.py corpus/blind_corpus.txt local_tokenizers/ratiotest
python fingerprint.py ratiotest --local local_tokenizers/ratiotest/tokenizer.json \
    --min-zipf 3 --min-len 5 --top 40
```

Predict the weight *ordering* (which pool got the biggest/smallest share)
before opening the recipe. Use **word-count in the drift list**, not peak
drift magnitude, as your signal — in the one trial run so far, the pool with
a single very-high-drift word (a rare proper noun) but few other
distinctive words turned out to have the *smallest* share, while the pool
with the most distinctive words in the top-40 had the largest. Magnitude
of any one word is noisy; density of recognizably on-theme words across the
whole list is a better proxy for how much of the corpus that pool actually
was.

## Results so far (informal, small sample — not a rigorous study)

**Presence detection: holds up.** Every blind trial where the question was
"which registers are present" got it right — 3/3 pools correctly identified
in the original blind mix, plus every single-pool sanity check surfaced
exactly the vocabulary you'd expect (nautical terms for seafaring,
Darwin/Einstein terms for science, screenplay verbs for movies). Tested
against corpora whose composition was genuinely unknown until reveal, across
both literary prose and movie-script registers.

**Ratio/proportion estimation: unreliable.** Across five `--pools` trials:
2 clean wins, 2 partial (right on the clearly-largest/smallest pool, wrong
on two that were close together), 1 clean miss. The pattern: word-count
density in the drift list tracks actual corpus proportion *only* when the
competing registers differ a lot in how much distinctive vocabulary they
naturally contain per page. `gothic_horror` (dialogue-driven, lexically
sparse) vs. `philosophy` (abstract-vocabulary-dense) broke the correlation
outright — gothic_horror's word-count stayed roughly flat (2-5 words)
while its actual share swung from 17% to 48% across trials. This isn't a
bug to patch (normalizing by each pool's known baseline density would just
be forcing the metric to agree with itself); it's a real boundary of what
raw drift can tell you.

**Fine-grained discrimination within a fixed format: not demonstrated.**
A three-decade movie-script trial (1980s/1990s/2000s, same format, `--dict-only`
stripping character names) only separated the pool that was clearly
different from the pack (smallest share, correctly called) — it couldn't
distinguish two similarly-sized pools once shared screenplay-format
vocabulary (`leans`, `stares`, `grabs`, `climbs`) was factored out. The
technique needs underlying registers to be genuinely lexically distinct,
not just administratively different (e.g. "made in a different decade").

**Overall verdict**: the core claim — that BPE merge order encodes something
real about training-corpus composition — holds up for detecting *what's
present*, is unreliable for estimating *how much* of each, and hasn't been
shown to work for sources that share format/register but differ only in
fine-grained ways like time period. That's narrower than "fingerprinting
works," and narrower than what the original README's already-known examples
implied — but it's now a tested result, not an assumed one.

These numbers are still a small, informal sample (5-7 trials per claim,
depending how you count), not a statistically powered study — treat this as
"here's what broke and what didn't," not a final word.

## Notes

- Available pools live in `corpus/pools.json`. Each pool has a `type`:
  - `"gutenberg"` — a list of Project Gutenberg book `ids`, plain literary prose.
  - `"imsdb"` — a list of `titles` (IMSDb URL slugs), movie/TV scripts. Spoken
    dialogue is a very different register from book prose (short sentences,
    contractions, interjections) and makes a good contrast pool. Find a slug
    from a script's URL on imsdb.com, e.g. `https://imsdb.com/scripts/Alien.html`
    → `"Alien"`.
  - Add more pools of either type directly to `pools.json` — no code changes
    needed. A new source type (e.g. subtitles, a different scrape target) needs
    a new `fetch_*` function in `make_corpus.py` plus a branch in `pool_text()`.
- `make_corpus.py --seed N` gives a reproducible (but still sealed-until-revealed)
  mix, useful for debugging the pipeline itself.
- The trained tokenizer uses GPT-2-style byte-level BPE, so `--style prefix_g`
  (the default for `--local`) is correct without further configuration.
- IMSDb script transcripts are copyrighted (unlike Gutenberg's public-domain
  books). Downloaded pages are cached under `corpus/raw/` and the pipeline's
  `.gitignore` already keeps that out of the repo -- fine for local
  experimentation, but don't redistribute the raw transcript text.
- During a blind run (no `--single`), `make_corpus.py` deliberately doesn't
  print which book/script it's downloading, and caches raw text under
  `corpus/raw/` with a hashed filename instead of the book id or slug --
  otherwise the download log or a directory listing would leak the recipe
  before you've made a prediction. `--single` runs keep human-readable
  filenames/logging since there's nothing to protect there.
- `fingerprint.py --dict-only` drops any word not in a system dictionary
  (with light suffix-stripping for inflected forms), which filters out
  proper nouns (character/place names) that otherwise dominate small,
  name-dense corpora like a handful of movie scripts. It's a different
  lens, not a strict improvement -- it also strips genuine proper-noun
  signal (e.g. `socrates`/`plato` in the philosophy pool), so compare
  with and without rather than treating it as a default-on cleanup.
- `movies_1980s`/`movies_1990s`/`movies_2000s` (genre-mixed within each
  decade, IMSDb scripts) exist for testing era discrimination specifically
  -- see the "fine-grained discrimination" result above for why that
  turned out to be a harder case than genre discrimination.
