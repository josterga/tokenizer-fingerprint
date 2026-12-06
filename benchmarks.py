#!/usr/bin/env python3
"""
benchmarks.py -- compare every cached tokenizer side by side.

Reads the pinned ladders (no models or downloads needed) and writes:

  figures/bench_probes.svg       how early each tokenizer learned four fixed
                                 word sets, relative to English frequency
  figures/bench_similarity.svg   how alike two tokenizers' learning orders are
  (plus *_dark.svg variants)     and prints a markdown summary table

    python benchmarks.py

Scores
  English alignment  Spearman correlation between a tokenizer's merge order
                     and English frequency order over its word list. 1.0 means
                     it learned words exactly as often as English uses them.
  Probe score        mean drift of a probe set's words, as a share of the word
                     list: +25 means those words were learned, on average, a
                     quarter of the list earlier than English frequency
                     predicts. Only probe words present in the list count.
  Similarity         Spearman correlation of two tokenizers' merge orders over
                     the words both lists contain.

The probe sets are fixed word lists chosen before looking at any model's
results, so a probe score isn't fitted to the outliers it reports.
"""
from __future__ import annotations

from pathlib import Path

from fingerprint import LANGS, fingerprint
from make_figure import FONT, THEMES, esc

MODELS = ["bert", "distilbert", "albert", "roberta", "gpt2", "whisper",
          "t5", "codeparrot", "codegen", "qwen", "inkling"]
LABELS = {"bert": "BERT", "distilbert": "DistilBERT", "albert": "ALBERT",
          "roberta": "RoBERTa", "gpt2": "GPT-2", "whisper": "Whisper", "t5": "T5",
          "codeparrot": "CodeParrot", "codegen": "CodeGen", "qwen": "Qwen 3.6/4",
          "inkling": "Inkling 2 mini"}

PROBES = {
    "Code": "array boolean integer lambda schema async struct iterator callback runtime "
            "debug config param parse compile syntax socket docker python kernel buffer "
            "render deploy query variable undefined github regex plugin token",
    "Fiction": "glanced sighed nodded shrugged whispered frowned muttered grinned smiled "
               "stared leaned gasped chuckled murmured blinked winced smirked",
    "Encyclopedic": "located species population district founded municipality province "
                    "genus village census parish county elected annual tributary",
    "Casual web": "awesome crazy stupid literally funny gonna wanna hilarious totally weird "
                  "kinda sucks dudes lmao congrats",
}
PROBES = {k: v.split() for k, v in PROBES.items()}

SEQ_LIGHT = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ_DARK = list(reversed(SEQ_LIGHT))  # dark surface: near-zero recedes to the darkest step


def spearman_from_ranks(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n < 3:
        return float("nan")
    ra = {v: i for i, v in enumerate(sorted(range(n), key=lambda i: a[i]))}
    rb = {v: i for i, v in enumerate(sorted(range(n), key=lambda i: b[i]))}
    d2 = sum((ra[i] - rb[i]) ** 2 for i in range(n))
    return 1 - 6 * d2 / (n * (n * n - 1))


def load(name: str) -> dict:
    drift = fingerprint(name, 5, 3.0, langs=LANGS)
    n = len(drift)
    merge = {w: mi for _, w, mi, _ in drift}
    freq = {w: fi for _, w, _, fi in drift}
    return {"name": name, "n": n, "drift": drift, "merge": merge,
            "norm": {w: d / n for d, w, _, _ in drift},
            "align": spearman_from_ranks([merge[w] for w in merge], [freq[w] for w in merge])}


def probe_scores(m: dict) -> dict:
    out = {}
    for probe, words in PROBES.items():
        hits = [m["norm"][w] for w in words if w in m["norm"]]
        out[probe] = (100 * sum(hits) / len(hits) if hits else None, len(hits))
    return out


def similarity(a: dict, b: dict) -> float:
    shared = [w for w in a["merge"] if w in b["merge"]]
    return spearman_from_ranks([a["merge"][w] for w in shared], [b["merge"][w] for w in shared])


def svg_open(w, h, theme, title, subtitle, label):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="{FONT}" role="img" aria-label="{esc(label)}">',
            f'<rect width="{w}" height="{h}" fill="{theme["surface"]}"/>',
            f'<text x="24" y="32" font-size="17" font-weight="600" fill="{theme["ink"]}">{esc(title)}</text>',
            f'<text x="24" y="54" font-size="13" fill="{theme["ink2"]}">{esc(subtitle)}</text>']


def render_probes(models: list[dict], theme: dict) -> str:
    label_w, panel_w, gap, row_h, top = 128, 200, 40, 26, 104
    W = 24 + label_w + len(PROBES) * panel_w + (len(PROBES) - 1) * gap + 24
    H = top + len(models) * row_h + 44
    lim = 80.0  # axis: -80 .. +80 (share of the word list, %)
    out = svg_open(W, H, theme, "Probe scores: how early each tokenizer learned a word set",
                   "Mean drift as % of the word list. Blue: learned earlier than English frequency "
                   "predicts. Red: later.",
                   "Probe scores by tokenizer for code, fiction, encyclopedic and casual web words")
    for i, m in enumerate(models):
        y = top + i * row_h + row_h / 2
        out.append(f'<text x="{24 + label_w - 10}" y="{y + 4:.1f}" font-size="12" text-anchor="end" '
                   f'fill="{theme["ink"]}">{esc(LABELS[m["name"]])}</text>')
    for p, probe in enumerate(PROBES):
        x0 = 24 + label_w + p * (panel_w + gap)
        zero = x0 + panel_w / 2
        sx = lambda v: zero + max(-lim, min(lim, v)) / lim * (panel_w / 2 - 4)
        out.append(f'<text x="{zero:.1f}" y="{top - 26}" font-size="13" font-weight="600" '
                   f'text-anchor="middle" fill="{theme["ink"]}">{esc(probe)}</text>')
        for t in (-lim, 0, lim):
            out.append(f'<text x="{sx(t):.1f}" y="{top - 8}" font-size="10" text-anchor="middle" '
                       f'fill="{theme["muted"]}">{t:+.0f}</text>' if t else
                       f'<text x="{sx(t):.1f}" y="{top - 8}" font-size="10" text-anchor="middle" '
                       f'fill="{theme["muted"]}">0</text>')
        out.append(f'<line x1="{zero:.1f}" x2="{zero:.1f}" y1="{top - 2}" y2="{top + len(models) * row_h}" '
                   f'stroke="{theme["axis"]}" stroke-width="1"/>')
        for i, m in enumerate(models):
            score, n = m["probes"][probe]
            yc = top + i * row_h + row_h / 2
            if score is None:
                out.append(f'<text x="{zero + 6:.1f}" y="{yc + 4:.1f}" font-size="11" '
                           f'fill="{theme["muted"]}">no words</text>')
                continue
            color = theme["over"] if score >= 0 else theme["under"]
            x1, x2 = sorted((zero, sx(score)))
            out.append(f'<rect x="{x1:.1f}" y="{yc - 7:.1f}" width="{max(x2 - x1, 1):.1f}" height="14" '
                       f'rx="3" fill="{color}"><title>{esc(LABELS[m["name"]])}, {esc(probe)}: '
                       f'{score:+.1f} ({n} of {len(PROBES[probe])} words in its list)</title></rect>')
            tx, anchor = (sx(score) + 5, "start") if score >= 0 else (sx(score) - 5, "end")
            if abs(score) > lim * 0.62:  # long bar: put the value inside the panel's opposite half
                tx, anchor = (zero - 5, "end") if score >= 0 else (zero + 5, "start")
            out.append(f'<text x="{tx:.1f}" y="{yc + 4:.1f}" font-size="11" text-anchor="{anchor}" '
                       f'fill="{theme["ink2"]}">{score:+.0f}</text>')
    out.append(f'<text x="24" y="{H - 16}" font-size="11" fill="{theme["muted"]}">'
               f'Word sets are fixed lists chosen before looking at results; see benchmarks.py.</text>')
    out.append("</svg>")
    return "\n".join(out)


def render_similarity(models: list[dict], sim: dict, theme: dict, ramp: list[str]) -> str:
    cell, label_w, top = 44, 120, 150
    k = len(models)
    W = 24 + label_w + k * cell + 90
    H = top + k * cell + 60
    vals = [v for (a, b), v in sim.items() if a != b]
    lo = min(vals)
    out = svg_open(W, H, theme, "Learning-order similarity between tokenizers",
                   "Spearman correlation of merge order over shared words. "
                   + ("Darker: more alike." if ramp is SEQ_LIGHT else "Brighter: more alike."),
                   "Heatmap of pairwise merge-order similarity between tokenizers")
    for i, m in enumerate(models):
        x = 24 + label_w + i * cell + cell / 2
        out.append(f'<text transform="translate({x + 4:.1f} {top - 8}) rotate(-50)" font-size="12" '
                   f'fill="{theme["ink"]}">{esc(LABELS[m["name"]])}</text>')
        out.append(f'<text x="{24 + label_w - 8}" y="{top + i * cell + cell / 2 + 4:.1f}" font-size="12" '
                   f'text-anchor="end" fill="{theme["ink"]}">{esc(LABELS[m["name"]])}</text>')
    for i, a in enumerate(models):
        for j, b in enumerate(models):
            v = sim[(a["name"], b["name"])]
            t = (v - lo) / (1 - lo) if v < 1 else 1.0
            step = min(len(ramp) - 1, int(t * (len(ramp) - 1) + 0.5))
            fill = ramp[step]
            x, y = 24 + label_w + j * cell, top + i * cell
            out.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cell - 2}" height="{cell - 2}" rx="3" '
                       f'fill="{fill}"><title>{esc(LABELS[a["name"]])} vs {esc(LABELS[b["name"]])}: '
                       f'{v:.2f}</title></rect>')
            dark_cell = step >= 7 if ramp is SEQ_LIGHT else step <= 5
            ink = "#ffffff" if dark_cell else "#0b0b0b"
            out.append(f'<text x="{x + cell / 2}" y="{y + cell / 2 + 4}" font-size="11" text-anchor="middle" '
                       f'fill="{ink}">{v:.2f}</text>')
    out.append(f'<text x="24" y="{H - 20}" font-size="11" fill="{theme["muted"]}">'
               f'Color scale runs from the lowest pair ({lo:.2f}) to 1.00.</text>')
    out.append("</svg>")
    return "\n".join(out)


def main():
    models = [load(n) for n in MODELS]
    for m in models:
        m["probes"] = probe_scores(m)
    sim = {(a["name"], b["name"]): (1.0 if a is b else similarity(a, b)) for a in models for b in models}

    out = Path("figures")
    out.mkdir(exist_ok=True)
    for mode, suffix, ramp in (("light", "", SEQ_LIGHT), ("dark", "_dark", SEQ_DARK)):
        (out / f"bench_probes{suffix}.svg").write_text(render_probes(models, THEMES[mode]))
        (out / f"bench_similarity{suffix}.svg").write_text(render_similarity(models, sim, THEMES[mode], ramp))

    probes = list(PROBES)
    print("| Tokenizer | Words | English alignment | " + " | ".join(probes) + " | Top overrepresented |")
    print("|---|---:|---:|" + "---:|" * len(probes) + "---|")
    for m in models:
        cells = [f"{s:+.0f}" if s is not None else "n/a" for s, _ in (m["probes"][p] for p in probes)]
        top = ", ".join(w for _, w, _, _ in m["drift"][:5])
        print(f"| {LABELS[m['name']]} | {m['n']:,} | {m['align']:.2f} | " + " | ".join(cells) + f" | {top} |")
    print("\nprobe coverage (words present / list size):")
    for m in models:
        print(f"  {m['name']:<11}", "  ".join(f"{p}: {n}/{len(PROBES[p])}" for p, (_, n) in m["probes"].items()))


if __name__ == "__main__":
    main()
