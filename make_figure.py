#!/usr/bin/env python3
"""
make_figure.py -- render the README's drift scatter for one tokenizer as a
pair of static SVGs (light and dark), from the cached ladders.

Each word is a point: x = merge rank (how early BPE learned it), y = freq
rank (how common it is in general English). Words on the diagonal were
learned in the order general English would predict. Words far above it were
learned early despite being rare (overrepresented in the training corpus);
words far below were learned late despite being common (underrepresented).

    python make_figure.py bert \
        --over glanced sighed nodded prefecture commune \
        --under smartphone congratulations hilarious stats
    # -> figures/bert_drift.svg, figures/bert_drift_dark.svg

Without --over/--under, the most extreme --label words at each end are used.
"""
import argparse
from pathlib import Path

from fingerprint import LANGS, fingerprint

THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781",
                  grid="#e1e0d9", axis="#c3c2b7", over="#2a78d6", under="#e34948",
                  dots="#898781"),
    "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", muted="#898781",
                 grid="#2c2c2a", axis="#383835", over="#3987e5", under="#e66767",
                 dots="#898781"),
}

W, H = 760, 580
L, R, T, B = 72, 24, 100, 64  # plot margins
PW, PH = W - L - R, H - T - B
FONT = "ui-sans-serif, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def nice_step(n: int) -> int:
    for step in (1000, 2000, 2500, 5000, 10000):
        if n / step <= 6:
            return step
    return 20000


def render(name: str, drift, over_words, under_words, theme: dict) -> str:
    n = max(max(mi, fi) for _, _, mi, fi in drift)
    sx = lambda v: L + v / n * PW
    sy = lambda v: T + PH - v / n * PH  # freq rank grows upward
    by_word = {w: row for row in drift for w in [row[1]]}
    over = [by_word[w] for w in over_words if w in by_word]
    under = [by_word[w] for w in under_words if w in by_word]
    hi = {w for _, w, _, _ in over + under}

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" font-family="{FONT}" role="img" '
           f'aria-label="{esc(name)} merge rank versus English frequency rank">',
           f'<rect width="{W}" height="{H}" fill="{theme["surface"]}"/>',
           f'<text x="{L}" y="30" font-size="17" font-weight="600" fill="{theme["ink"]}">'
           f'{esc(name)}: when BPE learned each word vs. how common it is in English</text>',
           f'<text x="{L}" y="52" font-size="13" fill="{theme["ink2"]}">'
           f'{len(drift):,} vocabulary words. Distance from the diagonal is drift.</text>']

    step = nice_step(n)
    for v in range(0, n + 1, step):
        out.append(f'<line x1="{L}" x2="{L + PW}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" '
                   f'stroke="{theme["grid"]}" stroke-width="1"/>')
        out.append(f'<text x="{L - 8}" y="{sy(v) + 4:.1f}" font-size="11" text-anchor="end" '
                   f'fill="{theme["muted"]}">{v:,}</text>')
        out.append(f'<text x="{sx(v):.1f}" y="{T + PH + 18}" font-size="11" text-anchor="middle" '
                   f'fill="{theme["muted"]}">{v:,}</text>')
    out.append(f'<line x1="{L}" x2="{L + PW}" y1="{T + PH}" y2="{T + PH}" '
               f'stroke="{theme["axis"]}" stroke-width="1"/>')
    out.append(f'<text x="{L + PW / 2}" y="{H - 18}" font-size="12" text-anchor="middle" '
               f'fill="{theme["ink2"]}">Merge rank (learned earlier ←)</text>')
    out.append(f'<text transform="translate(18 {T + PH / 2}) rotate(-90)" font-size="12" '
               f'text-anchor="middle" fill="{theme["ink2"]}">English frequency rank (rarer ↑)</text>')

    # context points: one path of zero-length round-capped segments
    pts = "".join(f"M{sx(mi):.0f} {sy(fi):.0f}h0" for _, w, mi, fi in drift if w not in hi)
    out.append(f'<path d="{pts}" stroke="{theme["dots"]}" stroke-opacity="0.22" '
               f'stroke-width="2" stroke-linecap="round" fill="none"/>')
    out.append(f'<line x1="{sx(0)}" y1="{sy(0)}" x2="{sx(n)}" y2="{sy(n)}" '
               f'stroke="{theme["ink2"]}" stroke-width="1" stroke-dasharray="4 4"/>')

    for group, color, anchor, dx in ((over, theme["over"], "start", 9),
                                     (under, theme["under"], "end", -9)):
        for d, w, mi, fi in group:
            x, y = sx(mi), sy(fi)
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" '
                       f'stroke="{theme["surface"]}" stroke-width="2"><title>{esc(w)}: '
                       f'merge rank {mi:,}, frequency rank {fi:,}, drift {d:+,}</title></circle>')
            out.append(f'<text x="{x + dx:.1f}" y="{y + 4:.1f}" font-size="12" text-anchor="{anchor}" '
                       f'fill="{theme["ink"]}">{esc(w)}</text>')

    # legend
    out.append(f'<circle cx="{L + 6}" cy="{T - 26}" r="4.5" fill="{theme["over"]}"/>'
               f'<text x="{L + 16}" y="{T - 22}" font-size="12" fill="{theme["ink2"]}">'
               f'Overrepresented: learned early, rare in English</text>')
    out.append(f'<circle cx="{L + 336}" cy="{T - 26}" r="4.5" fill="{theme["under"]}"/>'
               f'<text x="{L + 346}" y="{T - 22}" font-size="12" fill="{theme["ink2"]}">'
               f'Underrepresented: learned late, common in English</text>')
    out.append("</svg>")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("name", help="tokenizer name, as for fingerprint.py")
    ap.add_argument("--label", type=int, default=6, help="words to highlight at each extreme")
    ap.add_argument("--over", nargs="+", help="overrepresented words to highlight")
    ap.add_argument("--under", nargs="+", help="underrepresented words to highlight")
    ap.add_argument("--min-len", type=int, default=5)
    ap.add_argument("--min-zipf", type=float, default=3.0)
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()

    drift = fingerprint(args.name, args.min_len, args.min_zipf, langs=LANGS)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    for mode, suffix in (("light", ""), ("dark", "_dark")):
        path = out / f"{args.name}_drift{suffix}.svg"
        over = args.over or [w for _, w, _, _ in drift[:args.label]]
        under = args.under or [w for _, w, _, _ in drift[-args.label:]]
        path.write_text(render(args.name, drift, over, under, THEMES[mode]))
        print(path)


if __name__ == "__main__":
    main()
