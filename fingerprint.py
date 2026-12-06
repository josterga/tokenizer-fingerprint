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
    "codeparrot": {"model": "codeparrot/codeparrot",         "style": "prefix_g"},
    "codegen":    {"model": "Salesforce/codegen-350M-mono",  "style": "prefix_g"},
    # gated on Hugging Face -- `huggingface-cli login` with accepted access first
    "llama":      {"model": "meta-llama/Meta-Llama-3-8B",   "style": "prefix_u"},
    "mistral":    {"model": "mistralai/Mistral-7B-v0.1",    "style": "prefix_u"},
    # local Ollama models -- the tokenizer.json bundled with the model (`ollama pull` first).
    # Any installed tag of the first listed model that's present is used.
    # qwen3.6 and qwen4 ship an identical tokenizer, so one preset covers both.
    "qwen":       {"ollama": ["qwen3.6", "qwen4"],          "style": "prefix_g"},
    "inkling":    {"ollama": ["inkling-2-mini"],            "style": "prefix_g"},
}

TOKEN_RE = re.compile(r"([^\W\d_]+(?:'[^\W\d_]+)*)", re.UNICODE)

# languages checked when deciding whether a word clears --min-zipf. English
# only by default -- it's the interesting comparison baseline for this tool's
# actual use cases. Widening --langs *sounds* like a fix for borderline
# foreign words (e.g. French "faire" sits at en-zipf=3.14, just above the
# default 3.0 cutoff) but in practice trades that fragility for a worse
# problem: wordfreq's non-English corpora have the same short-substring
# noise issue --min-zipf is meant to filter (see below), so checking more
# languages multiplies the chances of a BPE stem fragment clearing the bar
# via *some* language rather than being genuinely foreign. Tested: opening
# gpt2's default filter to en+fr+de+es+it+pt+nl buries its real finding
# (harass, spokeswoman, marketable) under stem noise (techn, impro,
# respons) that scores just enough in French/German to pass. Raising
# --min-zipf to compensate doesn't cleanly separate them either -- many
# false positives are shared Latin/Germanic roots (commun, contro, extrem)
# that score respectably in *several* languages at once, so a stricter
# threshold pulls real per-tokenizer signal and cross-language noise down
# together instead of separating them. Left as an opt-in experiment via
# --langs, not the default, since it doesn't reliably improve on plain
# English-only filtering for this tool's actual use cases.
LANGS = ["en"]


def _max_zipf(word: str, langs: list[str]) -> float:
    from wordfreq import zipf_frequency
    return max(zipf_frequency(word, lang) for lang in langs)


# --dict-only filters out proper nouns (character names, place names) that
# clear the zipf bar just because they're common enough as names -- wordfreq
# scores "forrest" or "jules" nonzero without caring that they're names, not
# common vocabulary. A system dictionary only lists common-noun/verb/adj
# lemmas, so checking membership (with light suffix-stripping for inflected
# forms like "glances" -> "glance") separates real vocabulary signal from
# proper-noun noise. Most useful on small/personal-name-dense corpora (e.g.
# a handful of movie scripts) where a handful of characters can otherwise
# dominate the drift list.
_DICT_PATHS = ["/usr/share/dict/words", "/usr/dict/words"]
_dict_cache: set[str] | None = None


def _load_dict() -> set[str]:
    global _dict_cache
    if _dict_cache is not None:
        return _dict_cache
    for path in _DICT_PATHS:
        if os.path.exists(path):
            with open(path, encoding="utf-8", errors="replace") as fh:
                _dict_cache = {w.strip() for w in fh if w.strip() and w.strip()[0].islower()}
            return _dict_cache
    raise SystemExit(f"--dict-only needs a system dictionary; none found at {_DICT_PATHS}")


def _is_real_word(word: str) -> bool:
    words = _load_dict()
    candidates = [word]
    if word.endswith("es"):
        candidates.append(word[:-2])
    if word.endswith("s"):
        candidates.append(word[:-1])
    if word.endswith("ed"):
        candidates += [word[:-2], word[:-1]]
    if word.endswith("ing"):
        candidates += [word[:-3], word[:-3] + "e"]
    return any(c in words for c in candidates)


def _tail(items: list, n: int) -> list:
    """Last n items, without Python's list[-0:] == list[0:] footgun."""
    return items[len(items) - n:] if n > 0 else []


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


def load_vocab(preset: dict) -> dict[str, int]:
    """token -> id for a preset: a local Ollama model, a tokenizer.json path, or an HF model id."""
    if "ollama" in preset:
        from ollama_tokenizer import ollama_vocab
        return ollama_vocab(preset["ollama"])
    if "path" in preset:
        from transformers import PreTrainedTokenizerFast
        return PreTrainedTokenizerFast(tokenizer_file=preset["path"]).get_vocab()
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(preset["model"]).get_vocab()


def build_ladder(name: str, order_by: str, min_len: int, min_zipf: float,
                  refresh: bool = False, langs: list[str] = LANGS, dict_only: bool = False) -> dict:
    """Word-only vocab subset, ordered, re-indexed. Cached to disk as JSON."""
    if name not in PRESETS:
        raise SystemExit(f"unknown tokenizer '{name}'. known: {', '.join(PRESETS)}")

    os.makedirs(CACHE_DIR, exist_ok=True)
    langs_key = "-".join(langs) if langs != LANGS else "std"
    dict_key = ".dictonly" if dict_only else ""
    cache = os.path.join(CACHE_DIR, f"{name}.{order_by}.{min_len}.{min_zipf}.{langs_key}{dict_key}.json")
    if os.path.exists(cache) and not refresh:
        import json
        with open(cache) as fh:
            words = json.load(fh)
        return {"name": name, "words": words, "rank": {w: i for i, w in enumerate(words)}}

    try:
        from wordfreq import zipf_frequency
    except ImportError as exc:
        raise SystemExit(f"missing dependency: {exc}. run: pip install transformers wordfreq")

    print(f"building ladder '{name}' ({order_by})...", file=sys.stderr)
    preset = PRESETS[name]
    vocab = load_vocab(preset)
    style = preset["style"]

    seen: set[str] = set()
    words: list[str] = []
    # native id order == merge order; sorting here also fixes dedup precedence
    # (lowest id wins) even when we later re-sort by frequency.
    for token, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        w = _surface(token, style)
        if not w or not w.isalpha() or len(w) < min_len:
            continue
        w = w.lower()
        if w in seen:
            continue
        if _max_zipf(w, langs) <= min_zipf:
            continue
        if dict_only and not _is_real_word(w):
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
                 refresh: bool = False, langs: list[str] = LANGS,
                 dict_only: bool = False) -> list[tuple[int, str, int, int]]:
    """Rank-drift between a tokenizer's own merge order and real-world frequency.

    Same word set both ways (filtering happens before either sort), so the
    only difference is order. drift = freq_rank - merge_rank:
      +big  word learned early by BPE despite being rare in general English
            -> overrepresented in this model's training corpus
      -big  common English word BPE didn't need to learn until late
            -> underrepresented in this model's training corpus

    `langs` only affects which words clear --min-zipf (a word survives if
    it's common enough in *any* of these languages) -- freq_rank itself is
    always English-only, since that's the baseline being compared against.
    """
    kw = dict(min_len=min_len, min_zipf=min_zipf, refresh=refresh, langs=langs, dict_only=dict_only)
    merge = build_ladder(name, order_by="merge", **kw)
    freq = build_ladder(name, order_by="freq", **kw)
    drift = [(freq["rank"][w] - mi, w, mi, freq["rank"][w])
             for w, mi in merge["rank"].items()]
    drift.sort(reverse=True)
    return drift


def cmd_fingerprint(args):
    names = [args.tokenizer] + ([args.other] if args.other else [])
    for name in names:
        drift = fingerprint(name, args.min_len, args.min_zipf, args.refresh, args.langs, args.dict_only)
        print(f"\n=== {name}: overrepresented in training corpus "
              f"(learned early by BPE, rare in general English) ===")
        for d, w, mi, fi in drift[:args.top]:
            print(f"  {w:<20} merge_rank={mi:<7} freq_rank={fi:<7} drift=+{d}")
        print(f"\n=== {name}: underrepresented in training corpus "
              f"(common English, BPE learned it late) ===")
        for d, w, mi, fi in _tail(drift, args.top):
            print(f"  {w:<20} merge_rank={mi:<7} freq_rank={fi:<7} drift={d}")


def cmd_outliers(args):
    """Which words in a text sample are least/most native to a tokenizer's corpus."""
    try:
        text = open(args.outliers, encoding="utf-8").read()
    except OSError as exc:
        raise SystemExit(f"can't read --outliers file '{args.outliers}': {exc}")
    seen_words = sorted({m.group(1).lower() for m in TOKEN_RE.finditer(text)})

    drift_by_word = {w: (d, mi, fi) for d, w, mi, fi in
                      fingerprint(args.tokenizer, args.min_len, args.min_zipf, args.refresh,
                                  args.langs, args.dict_only)}
    hits = [(*drift_by_word[w], w) for w in seen_words if w in drift_by_word]
    missing = [w for w in seen_words if w not in drift_by_word]
    hits.sort(reverse=True)

    print(f"\n=== {args.tokenizer}: text words most OVERrepresented in its training corpus ===")
    for d, mi, fi, w in hits[:args.top]:
        print(f"  {w:<20} drift={d:+d}")
    print(f"\n=== {args.tokenizer}: text words most UNDERrepresented in its training corpus ===")
    for d, mi, fi, w in _tail(hits, args.top):
        print(f"  {w:<20} drift={d:+d}")
    if missing:
        print(f"\n({len(missing)}/{len(seen_words)} words filtered out or OOV for "
              f"{args.tokenizer}, e.g. {', '.join(missing[:8])})")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tokenizer", help=f"one of {list(PRESETS)}, or any name when paired with --local")
    p.add_argument("--local", metavar="TOKENIZER_JSON",
                   help="fingerprint a local tokenizer.json (e.g. from train_tokenizer.py) "
                        "instead of a preset -- registers `tokenizer` as its name")
    p.add_argument("--style", default="prefix_g", choices=["prefix_g", "prefix_u", "suffix_w", "bare"],
                   help="word-boundary marker style for --local (default: prefix_g, "
                        "matches train_tokenizer.py's byte-level BPE output)")
    p.add_argument("--other", help="also fingerprint a second tokenizer for comparison")
    p.add_argument("--outliers", metavar="FILE",
                   help="check a text file's words against the tokenizer's fingerprint "
                        "instead of listing the whole-vocab fingerprint")
    p.add_argument("--min-len", type=int, default=5)
    p.add_argument("--min-zipf", type=float, default=3.0,
                   help="raise to filter out short BPE substrings wordfreq scores nonzero")
    p.add_argument("--langs", type=lambda s: s.split(","), default=LANGS,
                   help="comma-separated language codes checked against --min-zipf "
                        "(a word survives if any language clears the bar); "
                        "default: en only. Experimental -- widening this tends to trade "
                        "one tokenizer's genuine signal for cross-language stem noise "
                        "rather than cleanly improving it, see LANGS comment in source")
    p.add_argument("--dict-only", action="store_true",
                   help="drop words not in a system dictionary (with light suffix-stripping "
                        "for inflected forms) -- filters out proper nouns (character/place "
                        "names) that clear --min-zipf just by being common as names. Useful "
                        "on small/name-dense corpora where a handful of names can dominate "
                        "the drift list; also strips genuine proper-noun signal (e.g. "
                        "philosophical figures referenced by name), so it's a different lens, "
                        "not a strict improvement -- compare with and without.")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--refresh", action="store_true", help="rebuild cached ladders")
    args = p.parse_args()

    if args.local:
        if not os.path.exists(args.local):
            raise SystemExit(f"--local file not found: {args.local}")
        PRESETS[args.tokenizer] = {"path": args.local, "style": args.style}

    if args.outliers and args.other:
        raise SystemExit("--other is ignored by --outliers (which only checks one "
                          "tokenizer's fingerprint) -- drop one of the two flags")

    if args.outliers:
        cmd_outliers(args)
    else:
        cmd_fingerprint(args)


if __name__ == "__main__":
    main()
