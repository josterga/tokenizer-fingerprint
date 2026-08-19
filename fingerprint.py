#!/usr/bin/env python3
"""
fingerprint.py — recover a tokenizer's training-corpus signature from its
own vocabulary, and check how closely a text sample's vocabulary matches it.

A BPE tokenizer's vocabulary is built by repeatedly merging the most
frequent symbol pair *in its training corpus*, in order. That means a
token's native vocab id is a frozen record of how early BPE needed it —
which, compared against a general-purpose English frequency ranking,
reveals words the training corpus leaned on more (or less) than general
English does. No access to the actual training data required.

  fingerprint  which words a tokenizer's own construction over/under-learned
               relative to general English
  outliers     apply that same comparison to an actual text sample, to see
               which words in it are least "native" to a tokenizer's corpus

This is a from-scratch, unsupervised, qualitative version of a real
research technique. For the calibrated, quantitative version (training
data mixture *percentages*, via a linear program over reference corpora),
see: Data Mixture Inference: What do BPE Tokenizers Reveal about their
Training Data? — https://arxiv.org/pdf/2407.16607

Usage:
  python fingerprint.py bert --min-zipf 3 --min-len 5 --top 20
  python fingerprint.py gpt2 --other whisper --min-zipf 3 --min-len 5
  python fingerprint.py bert --outliers draft.md

Requires: pip install transformers wordfreq
"""

from __future__ import annotations

import argparse
import os
import re
import sys

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ladders")

# style describes how a tokenizer marks a word-initial (or word-final) token.
PRESETS = {
    "gpt2":    {"model": "gpt2",                         "style": "prefix_g"},
    "clip":       {"model": "openai/clip-vit-base-patch32", "style": "suffix_w"},
    "whisper":    {"model": "openai/whisper-base",          "style": "prefix_g"},
    "bert":       {"model": "bert-base-uncased",            "style": "bare"},
    "roberta":    {"model": "roberta-base",                 "style": "prefix_g"},
    "distilbert": {"model": "distilbert-base-uncased",      "style": "bare"},
    "t5":         {"model": "t5-base",                      "style": "prefix_u"},
    "albert":     {"model": "albert-base-v2",                "style": "prefix_u"},
    # gated on Hugging Face -- `huggingface-cli login` with accepted access first
    "llama":      {"model": "meta-llama/Meta-Llama-3-8B",   "style": "prefix_u"},
    "mistral":    {"model": "mistralai/Mistral-7B-v0.1",    "style": "prefix_u"},
}

TOKEN_RE = re.compile(r"([A-Za-z']+)")


def _surface(token: str, style: str) -> str | None:
    """Strip a tokenizer's word-boundary marker. None = not word-initial."""
    if style == "prefix_g":                       # GPT-2 / RoBERTa / Whisper: "Ġword"
        return token[1:] if token.startswith("Ġ") else None
    if style == "prefix_u":                        # SentencePiece: "▁word" (T5, Llama, Mistral...)
        return token[1:] if token.startswith("▁") else None
    if style == "suffix_w":                        # CLIP: "word</w>"
        return token[:-4] if token.endswith("</w>") else None
    if style == "bare":                            # WordPiece: subwords are "##x"
        return None if token.startswith("##") or token.startswith("[") else token
    raise ValueError(f"unknown style: {style}")


def build_ladder(name: str, order_by: str, min_len: int, min_zipf: float,
                  refresh: bool = False) -> dict:
    """Word-only vocab subset, ordered, re-indexed. Cached to disk as JSON."""
    if name not in PRESETS:
        raise SystemExit(f"unknown tokenizer '{name}'. known: {', '.join(PRESETS)}")

    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"{name}.{order_by}.{min_len}.{min_zipf}.json")
    if os.path.exists(cache) and not refresh:
        import json
        with open(cache) as fh:
            words = json.load(fh)
        return {"name": name, "words": words, "rank": {w: i for i, w in enumerate(words)}}

    try:
        from transformers import AutoTokenizer
        from wordfreq import zipf_frequency
    except ImportError as exc:
        raise SystemExit(f"missing dependency: {exc}. run: pip install transformers wordfreq")

    print(f"building ladder '{name}' ({order_by})...", file=sys.stderr)
    tok = AutoTokenizer.from_pretrained(PRESETS[name]["model"])
    style = PRESETS[name]["style"]

    seen: set[str] = set()
    words: list[str] = []
    # native id order == merge order; sorting here also fixes dedup precedence
    # (lowest id wins) even when we later re-sort by frequency.
    for token, tid in sorted(tok.get_vocab().items(), key=lambda kv: kv[1]):
        w = _surface(token, style)
        if not w or not w.isalpha() or len(w) < min_len:
            continue
        w = w.lower()
        if w in seen:
            continue
        if zipf_frequency(w, "en") <= min_zipf:
            continue
        seen.add(w)
        words.append(w)

    if order_by == "freq":
        words.sort(key=lambda w: -zipf_frequency(w, "en"))

    import json
    with open(cache, "w") as fh:
        json.dump(words, fh)
    return {"name": name, "words": words, "rank": {w: i for i, w in enumerate(words)}}


def fingerprint(name: str, min_len: int, min_zipf: float,
                 refresh: bool = False) -> list[tuple[int, str, int, int]]:
    """Rank-drift between a tokenizer's own merge order and real-world frequency.

    Same word set both ways (filtering happens before either sort), so the
    only difference is order. drift = freq_rank - merge_rank:
      +big  word learned early by BPE despite being rare in general English
            -> overrepresented in this model's training corpus
      -big  common English word BPE didn't need to learn until late
            -> underrepresented in this model's training corpus
    """
    kw = dict(min_len=min_len, min_zipf=min_zipf, refresh=refresh)
    merge = build_ladder(name, order_by="merge", **kw)
    freq = build_ladder(name, order_by="freq", **kw)
    drift = [(freq["rank"][w] - mi, w, mi, freq["rank"][w])
             for w, mi in merge["rank"].items()]
    drift.sort(reverse=True)
    return drift


def cmd_fingerprint(args):
    names = [args.tokenizer] + ([args.other] if args.other else [])
    for name in names:
        drift = fingerprint(name, args.min_len, args.min_zipf, args.refresh)
        print(f"\n=== {name}: overrepresented in training corpus "
              f"(learned early by BPE, rare in general English) ===")
        for d, w, mi, fi in drift[:args.top]:
            print(f"  {w:<20} merge_rank={mi:<7} freq_rank={fi:<7} drift=+{d}")
        print(f"\n=== {name}: underrepresented in training corpus "
              f"(common English, BPE learned it late) ===")
        for d, w, mi, fi in drift[-args.top:]:
            print(f"  {w:<20} merge_rank={mi:<7} freq_rank={fi:<7} drift={d}")


def cmd_outliers(args):
    """Which words in a text sample are least/most native to a tokenizer's corpus."""
    text = open(args.outliers).read()
    seen_words = sorted({m.group(1).lower() for m in TOKEN_RE.finditer(text)})

    drift_by_word = {w: (d, mi, fi) for d, w, mi, fi in
                      fingerprint(args.tokenizer, args.min_len, args.min_zipf, args.refresh)}
    hits = [(*drift_by_word[w], w) for w in seen_words if w in drift_by_word]
    missing = [w for w in seen_words if w not in drift_by_word]
    hits.sort(reverse=True)

    print(f"\n=== {args.tokenizer}: text words most OVERrepresented in its training corpus ===")
    for d, mi, fi, w in hits[:args.top]:
        print(f"  {w:<20} drift={d:+d}")
    print(f"\n=== {args.tokenizer}: text words most UNDERrepresented in its training corpus ===")
    for d, mi, fi, w in hits[-args.top:]:
        print(f"  {w:<20} drift={d:+d}")
    if missing:
        print(f"\n({len(missing)}/{len(seen_words)} words filtered out or OOV for "
              f"{args.tokenizer}, e.g. {', '.join(missing[:8])})")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tokenizer", help=f"one of {list(PRESETS)}")
    p.add_argument("--other", help="also fingerprint a second tokenizer for comparison")
    p.add_argument("--outliers", metavar="FILE",
                   help="check a text file's words against the tokenizer's fingerprint "
                        "instead of listing the whole-vocab fingerprint")
    p.add_argument("--min-len", type=int, default=5)
    p.add_argument("--min-zipf", type=float, default=3.0,
                   help="raise to filter out short BPE substrings wordfreq scores nonzero")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--refresh", action="store_true", help="rebuild cached ladders")
    args = p.parse_args()

    if args.outliers:
        cmd_outliers(args)
    else:
        cmd_fingerprint(args)


if __name__ == "__main__":
    main()
