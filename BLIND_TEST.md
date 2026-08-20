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

- Available pools live in `corpus/pools.json`. Each is a handful of Project
  Gutenberg book IDs chosen for a distinct, recognizable register.
- `make_corpus.py --seed N` gives a reproducible (but still sealed-until-revealed)
  mix, useful for debugging the pipeline itself.
- The trained tokenizer uses GPT-2-style byte-level BPE, so `--style prefix_g`
  (the default for `--local`) is correct without further configuration.
