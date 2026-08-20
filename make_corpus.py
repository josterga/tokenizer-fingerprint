#!/usr/bin/env python3
"""
make_corpus.py — build a blind training corpus for fingerprint.py's blind-test
protocol (see BLIND_TEST.md).

Downloads a handful of source pools (corpus/pools.json), each pool a distinct,
recognizable register -- either Project Gutenberg books (gothic horror,
children's stories, philosophy, seafaring adventure, manners/romance,
science) or movie/TV transcripts scraped from IMSDb (spoken dialogue --
short sentences, contractions, a very different BPE profile from literary
prose). Randomly picks a subset of pools and a random mixing ratio, then
writes:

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
  python make_corpus.py --pools seafaring,science,gothic_horror
                                           # fixed pools, sealed *ratio* only --
                                           # tests whether drift magnitude tracks
                                           # corpus proportion, not just presence
  python make_corpus.py --seed 42         # reproducible mix for debugging

Requires: stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import html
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

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; tokenizer-fingerprint corpus builder)"}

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


def _get(url: str) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _fetch_from_old_dir(book_id: int) -> str | None:
    """Fallback for pre-standardization books: scrape files/{id}/old/ for a .txt link."""
    listing_url = f"https://www.gutenberg.org/files/{book_id}/old/"
    try:
        listing = _get(listing_url)
    except urllib.error.HTTPError:
        return None
    names = re.findall(r'href="([^"?/]+\.txt)"', listing)
    if not names:
        return None
    # prefer the plain "{id}.txt"-shaped name over dated/variant ones
    names.sort(key=lambda n: (n != f"{book_id}.txt", len(n)))
    return _get(listing_url + urllib.parse.quote(names[0]))


def _cache_name(key: str, blind: bool) -> str:
    # In blind mode the cache filename must not leak which book/script this
    # is -- a directory listing of corpus/raw/ is as much a leak as printing
    # the id/slug would be. Hash the key instead of using it verbatim.
    if blind:
        return hashlib.sha256(key.encode()).hexdigest()[:24] + ".txt"
    return re.sub(r"[^A-Za-z0-9.,()-]", "_", key) + ".txt"


def fetch_book(book_id: int, blind: bool = False) -> str:
    """Download (or read cached) plain-text Gutenberg book, stripped of boilerplate."""
    os.makedirs(RAW_DIR, exist_ok=True)
    cache = os.path.join(RAW_DIR, _cache_name(f"gutenberg-{book_id}", blind))
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as fh:
            return fh.read()

    print("downloading source text..." if blind else f"downloading gutenberg #{book_id}...")
    raw = None
    for pattern in GUTENBERG_URL_PATTERNS:
        try:
            raw = _get(pattern.format(id=book_id))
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


IMSDB_URL = "https://imsdb.com/scripts/{slug}.html"
PRE_RE = re.compile(r"<pre>(.*?)</pre>", re.DOTALL | re.IGNORECASE)
TAG_RE = re.compile(r"<[^>]+>")


def fetch_transcript(slug: str, blind: bool = False) -> str:
    """Download (or read cached) a movie/TV script from IMSDb, stripped of HTML.

    `slug` is the IMSDb URL slug, e.g. "Matrix,-The" for
    https://imsdb.com/scripts/Matrix,-The.html -- find it from a script's
    page URL on imsdb.com.
    """
    os.makedirs(RAW_DIR, exist_ok=True)
    cache = os.path.join(RAW_DIR, _cache_name(f"imsdb-{slug}", blind))
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as fh:
            return fh.read()

    print("downloading source text..." if blind else f"downloading imsdb script '{slug}'...")
    raw = _get(IMSDB_URL.format(slug=urllib.parse.quote(slug)))
    m = PRE_RE.search(raw)
    if not m:
        raise SystemExit(f"couldn't find script text on imsdb for '{slug}' -- check "
                          f"https://imsdb.com/scripts/{urllib.parse.quote(slug)}.html "
                          f"and confirm the slug matches the page URL exactly")
    body = html.unescape(TAG_RE.sub("", m.group(1)))

    with open(cache, "w", encoding="utf-8") as fh:
        fh.write(body)
    return body


def pool_text(pool: dict, blind: bool = False) -> str:
    if pool["type"] == "gutenberg":
        return "\n\n".join(fetch_book(bid, blind) for bid in pool["ids"])
    if pool["type"] == "imsdb":
        return "\n\n".join(fetch_transcript(slug, blind) for slug in pool["titles"])
    raise SystemExit(f"unknown pool type '{pool['type']}'. known: gutenberg, imsdb")


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def build_mix(pools: dict[str, dict], chosen: dict[str, float], rng: random.Random, blind: bool = False) -> str:
    """Sample paragraphs from each chosen pool proportional to its weight, shuffle, join."""
    all_paras: list[str] = []
    for name, weight in chosen.items():
        text = pool_text(pools[name], blind)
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
    ap.add_argument("--pools", metavar="POOL1,POOL2,...",
                    help="fix which pools are mixed (their names aren't secret -- you typed them) "
                         "but still randomize and seal the *ratio*. Tests whether drift magnitude "
                         "tracks corpus proportion, not just presence/absence.")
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
    elif args.pools:
        names = args.pools.split(",")
        unknown = [n for n in names if n not in pools]
        if unknown:
            raise SystemExit(f"unknown pool(s): {', '.join(unknown)}. known: {', '.join(pools)}")
        seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**31)
        rng = random.Random(seed)
        raw_weights = [rng.random() + 0.2 for _ in names]  # avoid near-zero slivers
        total = sum(raw_weights)
        chosen = {name: w / total for name, w in zip(names, raw_weights)}
        recipe = {"mode": "blind-ratio", "pools": chosen, "seed": seed}
    else:
        seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**31)
        rng = random.Random(seed)
        n = rng.randint(2, min(4, len(pools)))
        names = rng.sample(list(pools), n)
        raw_weights = [rng.random() + 0.2 for _ in names]  # avoid near-zero slivers
        total = sum(raw_weights)
        chosen = {name: w / total for name, w in zip(names, raw_weights)}
        recipe = {"mode": "blind", "pools": chosen, "seed": seed}

    # ratio (and, for full blind mode, pool identity too) must stay out of any
    # side channel -- download logs and raw-cache filenames get anonymized
    # whenever the recipe isn't fully known upfront (--pools names the pools
    # but still hides the weights, so it's blind too).
    text = build_mix(pools, chosen, rng, blind=not args.single)

    os.makedirs(CORPUS_DIR, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as fh:
        fh.write(text)
    with open(RECIPE_FILE, "w") as fh:
        json.dump(recipe, fh, indent=2)

    print(f"wrote {OUT_FILE} ({len(text):,} chars)")
    if args.single:
        print(f"single-pool sanity check: '{args.single}' (recipe visible, not sealed)")
    elif args.pools:
        print(f"pools fixed: {', '.join(sorted(chosen))} -- ratio sealed to {RECIPE_FILE}, "
              f"don't open it until you've written down your fingerprint predictions")
    else:
        print(f"recipe sealed to {RECIPE_FILE} -- don't open it until you've written "
              f"down your fingerprint predictions")


if __name__ == "__main__":
    main()
