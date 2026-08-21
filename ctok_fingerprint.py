#!/usr/bin/env python3
"""
ctok_fingerprint.py — approximate fingerprint.py's technique against Claude's
tokenizer, as reconstructed offline by github.com/sanderland/ctok.

fingerprint.py's technique needs a tokenizer's native vocab id order as a
proxy for BPE merge order (lower id = merged earlier = needed sooner by the
training corpus). Anthropic never publishes that ordering, and ctok doesn't
recover it either -- it only proves, via calibrated `count_tokens` probes,
that a given piece costs exactly one token. There is no rank to diff against
wordfreq.

What ctok *does* give us is a binary signal per word: does it round-trip as a
single token, or does Claude's ~15k-piece vocabulary have to fragment it?
That's a weaker, presence-only version of the same idea:

  - a RARE word that still tokenizes as a single token is surprising --
    Claude's vocab is small (~15k pieces vs. GPT-2's ~50k), so single-token
    status for anything but common English is a sign the training corpus
    needed that exact word often enough to earn a dedicated piece.
  - a COMMON word that still fragments into multiple tokens is the opposite
    surprise -- a word ordinary English users would expect on tap that
    Claude's vocab didn't prioritize.

This is NOT the same measurement as fingerprint.py's rank-drift and can't be
compared numerically to it -- no ranking, just membership. Treat it as "which
words got a dedicated token" rather than "how early did BPE learn this word."

Requires: pip install ctok wordfreq  (ctok needs Python >= 3.12)

Usage:
  python ctok_fingerprint.py --version 4.7 --top 20
  python ctok_fingerprint.py --version 3.0 --min-zipf 3.5 --n-words 30000
"""

from __future__ import annotations

import argparse
import itertools
import sys


def scan(version: str, n_words: int, min_len: int, min_zipf: float):
    import ctok
    from ctok.main import _family, _model
    from wordfreq import iter_wordlist, zipf_frequency

    overhead = _model(_family(version)).message_overhead

    single: list[tuple[float, str]] = []   # (zipf, word) -- words that survive as 1 token
    multi: list[tuple[float, str, int]] = []  # (zipf, word, token_count) -- words that fragment

    seen = 0
    for word in iter_wordlist("en"):
        if seen >= n_words:
            break
        if not word.isalpha() or len(word) < min_len:
            continue
        zipf = zipf_frequency(word, "en")
        if zipf <= min_zipf:
            continue
        seen += 1
        n = len(ctok.tokenize(word, version)) - overhead
        if n <= 1:
            single.append((zipf, word))
        else:
            multi.append((zipf, word, n))

    single.sort()                      # rarest single-token words first
    multi.sort(key=lambda t: -t[0])    # most-common fragmenting words first
    return single, multi, seen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", default="4.7", help='ctok tokenizer version: "3.0" or "4.7" (default: 4.7)')
    p.add_argument("--n-words", type=int, default=20000, help="how many wordfreq candidates to scan")
    p.add_argument("--min-len", type=int, default=5)
    p.add_argument("--min-zipf", type=float, default=3.0)
    p.add_argument("--top", type=int, default=20)
    args = p.parse_args()

    try:
        single, multi, seen = scan(args.version, args.n_words, args.min_len, args.min_zipf)
    except ImportError as exc:
        raise SystemExit(f"missing dependency: {exc}. run: pip install ctok wordfreq (ctok needs Python >= 3.12)")

    print(f"scanned {seen} candidate words (min-len={args.min_len}, min-zipf={args.min_zipf}, "
          f"version={args.version})", file=sys.stderr)

    print(f"\n=== ctok {args.version}: rare words that STILL got a dedicated token "
          f"(surprising single-token status) ===")
    for zipf, w in single[:args.top]:
        print(f"  {w:<20} zipf={zipf:.2f}")

    print(f"\n=== ctok {args.version}: common words that STILL fragment into multiple tokens "
          f"(surprising multi-token status) ===")
    for zipf, w, n in multi[:args.top]:
        print(f"  {w:<20} zipf={zipf:.2f}  tokens={n}")


if __name__ == "__main__":
    main()
