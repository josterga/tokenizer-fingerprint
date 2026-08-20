#!/usr/bin/env python3
"""
train_tokenizer.py — train a from-scratch byte-level BPE tokenizer on a local
text corpus, saved in a form fingerprint.py can load directly (see
BLIND_TEST.md).

Uses GPT-2-style byte-level BPE (same "Ġword" word-boundary marker as GPT-2 /
RoBERTa / Whisper), so the resulting tokenizer.json is compatible with
fingerprint.py's existing "prefix_g" style with no further changes needed.

Usage:
  python train_tokenizer.py corpus/blind_corpus.txt local_tokenizers/blindcorpus
  python train_tokenizer.py corpus/blind_corpus.txt local_tokenizers/seafaring --vocab-size 16000

Requires: pip install tokenizers
"""

from __future__ import annotations

import argparse
import os


def train(corpus_path: str, out_dir: str, vocab_size: int) -> None:
    from tokenizers import ByteLevelBPETokenizer

    tok = ByteLevelBPETokenizer()
    tok.train(
        files=[corpus_path],
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
    )

    os.makedirs(out_dir, exist_ok=True)
    tok.save(os.path.join(out_dir, "tokenizer.json"))
    print(f"trained {vocab_size}-token BPE tokenizer -> {out_dir}/tokenizer.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", help="path to training text file")
    ap.add_argument("out_dir", help="directory to write tokenizer.json into")
    ap.add_argument("--vocab-size", type=int, default=32000)
    args = ap.parse_args()

    if not os.path.exists(args.corpus):
        raise SystemExit(f"corpus file not found: {args.corpus}")

    try:
        train(args.corpus, args.out_dir, args.vocab_size)
    except ImportError as exc:
        raise SystemExit(f"missing dependency: {exc}. run: pip install tokenizers")


if __name__ == "__main__":
    main()
