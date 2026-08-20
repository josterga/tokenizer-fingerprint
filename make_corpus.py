#!/usr/bin/env python3
"""
make_corpus.py — build a blind training corpus for fingerprint.py's blind-test
protocol (see BLIND_TEST.md).

Downloads a handful of Project Gutenberg book pools (corpus/pools.json), each
pool a distinct, recognizable register (gothic horror, children's stories,
philosophy, seafaring adventure, manners/romance, science). Randomly picks a
subset of pools and a random mixing ratio, then writes:

  corpus/blind_corpus.txt     -- the mixed training text (safe to inspect
                                  after analysis, but don't peek at which
                                  books came from where until you're done
                                  predicting)
  corpus/recipe.sealed.json   -- which pools + ratios + seed were used
                                  (gitignored -- don't open until you've
                                  written down your fingerprint predictions)

Usage:
  python make_corpus.py                  # random blind mix of 2-4 pools
  python make_corpus.py --single seafaring  # one named pool, no randomness --
                                             # use this first as a sanity check
  python make_corpus.py --seed 42         # reproducible mix for debugging

Requires: stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS_DIR = os.path.join(HERE, "corpus")
RAW_DIR = os.path.join(CORPUS_DIR, "raw")
POOLS_FILE = os.path.join(CORPUS_DIR, "pools.json")
OUT_FILE = os.path.join(CORPUS_DIR, "blind_corpus.txt")
RECIPE_FILE = os.path.join(CORPUS_DIR, "recipe.sealed.json")

# Gutenberg's plain-text path isn't consistent across books -- older entries
# (pre-dating the standardized "{id}-0.txt" release) live under files/{id}/old/
# instead, often under a title-derived filename rather than the book id. Try
# the common patterns in order; older books need the directory listing
# scraped for their actual filename.
GUTENBERG_URL_PATTERNS = [
    "https://www.gutenberg.org/files/{id}/{id}-0.txt",
    "https://www.gutenberg.org/files/{id}/{id}.txt",
    "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt",
]
START_RE = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE)
END_RE = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", re.IGNORECASE)

TARGET_BYTES = 8_000_000  # ~8MB total corpus


def _fetch_from_old_dir(book_id: int) -> str | None:
    """Fallback for pre-standardization books: scrape files/{id}/old/ for a .txt link."""
    listing_url = f"https://www.gutenberg.org/files/{book_id}/old/"
    try:
        with urllib.request.urlopen(listing_url) as resp:
            listing = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError:
        return None
    names = re.findall(r'href="([^"?/]+\.txt)"', listing)
    if not names:
        return None
    # prefer the plain "{id}.txt"-shaped name over dated/variant ones
    names.sort(key=lambda n: (n != f"{book_id}.txt", len(n)))
    with urllib.request.urlopen(listing_url + urllib.parse.quote(names[0])) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_book(book_id: int) -> str:
    """Download (or read cached) plain-text Gutenberg book, stripped of boilerplate."""
    os.makedirs(RAW_DIR, exist_ok=True)
    cache = os.path.join(RAW_DIR, f"{book_id}.txt")
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as fh:
            return fh.read()

    print(f"downloading gutenberg #{book_id}...")
    raw = None
    for pattern in GUTENBERG_URL_PATTERNS:
        try:
            with urllib.request.urlopen(pattern.format(id=book_id)) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            break
        except urllib.error.HTTPError:
            continue
    if raw is None:
        raw = _fetch_from_old_dir(book_id)
    if raw is None:
        raise SystemExit(f"couldn't find a plain-text release for gutenberg #{book_id} "
                          f"under any known URL pattern -- check https://www.gutenberg.org/ebooks/{book_id} "
                          f"and pick a different book id for this pool")

    start = START_RE.search(raw)
    end = END_RE.search(raw)
    body = raw[start.end():end.start()] if start and end else raw

    with open(cache, "w", encoding="utf-8") as fh:
        fh.write(body)
    return body


def pool_text(book_ids: list[int]) -> str:
    return "\n\n".join(fetch_book(bid) for bid in book_ids)


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def build_mix(pools: dict[str, list[int]], chosen: dict[str, float], rng: random.Random) -> str:
    """Sample paragraphs from each chosen pool proportional to its weight, shuffle, join."""
    all_paras: list[str] = []
    for name, weight in chosen.items():
        text = pool_text(pools[name])
        paras = paragraphs(text)
        target_chars = int(TARGET_BYTES * weight)
        picked: list[str] = []
        total = 0
        rng.shuffle(paras)
        for p in paras:
            if total >= target_chars:
                break
            picked.append(p)
            total += len(p)
        all_paras.extend(picked)
    rng.shuffle(all_paras)
    return "\n\n".join(all_paras)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--single", metavar="POOL", help="build from one named pool only, no blinding (sanity check)")
    ap.add_argument("--seed", type=int, default=None, help="override the random seed (default: random)")
    args = ap.parse_args()

    with open(POOLS_FILE) as fh:
        pools = json.load(fh)

    if args.single:
        if args.single not in pools:
            raise SystemExit(f"unknown pool '{args.single}'. known: {', '.join(pools)}")
        rng = random.Random(args.seed if args.seed is not None else 0)
        chosen = {args.single: 1.0}
        recipe = {"mode": "single", "pools": chosen, "seed": args.seed}
    else:
        seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**31)
        rng = random.Random(seed)
        n = rng.randint(2, min(4, len(pools)))
        names = rng.sample(list(pools), n)
        raw_weights = [rng.random() + 0.2 for _ in names]  # avoid near-zero slivers
        total = sum(raw_weights)
        chosen = {name: w / total for name, w in zip(names, raw_weights)}
        recipe = {"mode": "blind", "pools": chosen, "seed": seed}

    text = build_mix(pools, chosen, rng)

    os.makedirs(CORPUS_DIR, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as fh:
        fh.write(text)
    with open(RECIPE_FILE, "w") as fh:
        json.dump(recipe, fh, indent=2)

    print(f"wrote {OUT_FILE} ({len(text):,} chars)")
    if args.single:
        print(f"single-pool sanity check: '{args.single}' (recipe visible, not sealed)")
    else:
        print(f"recipe sealed to {RECIPE_FILE} -- don't open it until you've written "
              f"down your fingerprint predictions")


if __name__ == "__main__":
    main()
