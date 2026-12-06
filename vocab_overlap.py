#!/usr/bin/env python3
"""
vocab_overlap.py -- check whether two tokenizers are the same tokenizer.

A model that reuses another's tokenizer inherits its merge order, so its
fingerprint says nothing new about its own training data. This compares two
vocabularies token by token: how many tokens they share, and how many sit at
the same id.

Tokenizer references:
  <preset>            any name in fingerprint.py's PRESETS (gpt2, bert, qwen, ...)
  hf:<model id>       a Hugging Face model, e.g. hf:Salesforce/codegen-350M-mono
  ollama:<name[:tag]> a local Ollama model, e.g. ollama:qwen3.6
  tiktoken:<name>     an OpenAI tiktoken encoding, e.g. tiktoken:o200k_base
                      (downloaded once to ~/.cache/tokenizer-fingerprint/)

    python vocab_overlap.py gpt2 codegen
    python vocab_overlap.py inkling tiktoken:o200k_base
"""
from __future__ import annotations

import argparse
import base64
import os
import urllib.request

from fingerprint import PRESETS, load_vocab

TIKTOKEN_URL = "https://openaipublic.blob.core.windows.net/encodings/{}.tiktoken"
CACHE = os.path.expanduser("~/.cache/tokenizer-fingerprint")


def _byte_to_unicode() -> dict[int, str]:
    """GPT-2's byte -> printable-character map, used by byte-level BPE vocabs on Hugging Face."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def tiktoken_vocab(name: str) -> dict[str, int]:
    """A tiktoken encoding, re-spelled in the byte-level BPE alphabet so it compares with HF vocabs."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{name}.tiktoken")
    if not os.path.exists(path):
        urllib.request.urlretrieve(TIKTOKEN_URL.format(name), path)
    enc = _byte_to_unicode()
    vocab = {}
    with open(path) as fh:
        for line in fh:
            tok, rank = line.split()
            vocab["".join(enc[b] for b in base64.b64decode(tok))] = int(rank)
    return vocab


def resolve(ref: str) -> dict[str, int]:
    kind, _, arg = ref.partition(":")
    if kind == "hf":
        return load_vocab({"model": arg})
    if kind == "ollama":
        return load_vocab({"ollama": arg})
    if kind == "tiktoken":
        return tiktoken_vocab(arg)
    if ref in PRESETS:
        return load_vocab(PRESETS[ref])
    raise SystemExit(f"unknown tokenizer '{ref}'. presets: {', '.join(PRESETS)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args()
    va, vb = resolve(args.a), resolve(args.b)
    shared = va.keys() & vb.keys()
    same_id = sum(1 for t in shared if va[t] == vb[t])
    print(f"{args.a}: {len(va):,} tokens   {args.b}: {len(vb):,} tokens")
    print(f"shared tokens:          {len(shared):,} ({len(shared) / min(len(va), len(vb)):.1%} of the smaller)")
    print(f"same token at same id:  {same_id:,} ({same_id / min(len(va), len(vb)):.1%} of the smaller)")
    smaller = min(len(va), len(vb))
    if same_id == smaller:
        print("verdict: same tokenizer (the smaller vocabulary sits inside the larger at identical ids)")
    elif same_id / smaller > 0.9:
        print("verdict: mostly the same tokenizer, with changes")
    elif len(shared) / smaller > 0.9:
        print("verdict: largely the same tokens, numbered differently (merge order not inherited)")
    else:
        print("verdict: different tokenizers")


if __name__ == "__main__":
    main()
