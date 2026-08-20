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
