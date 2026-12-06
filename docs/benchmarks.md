# Benchmarks: every tokenizer side by side

`python benchmarks.py` scores every cached tokenizer the same way, from the
pinned ladders, and redraws the charts below. **English alignment** is the
Spearman correlation between merge order and English frequency order (1.0:
learned exactly as often as English uses the words). The four **probe**
columns are fixed word sets, chosen before looking at any results (listed
in `benchmarks.py`): the mean drift of the set's words, as a percentage of
the word list. +50 means those words were learned, on average, half the
list earlier than English frequency predicts.

| Tokenizer | Words | English alignment | Code | Fiction | Encyclopedic | Casual web | Top overrepresented |
|---|---:|---:|---:|---:|---:|---:|---|
| BERT | 16,921 | 0.84 | -8 | +66 | +17 | -27 | doesn, glanced, sighed, nodded, terminus |
| DistilBERT | 16,921 | 0.84 | -8 | +66 | +17 | -27 | doesn, glanced, sighed, nodded, terminus |
| ALBERT | 15,841 | 0.85 | -4 | +65 | +17 | -23 | glanced, doesn, sighed, neuro, nodded |
| RoBERTa | 17,074 | 0.84 | -9 | -4 | -6 | -29 | doesn, spokeswoman, kavanaugh, rewritten, pyongyang |
| GPT-2 | 17,074 | 0.89 | +35 | +30 | -7 | -16 | sever, doesn, franc, neuro, georg |
| Whisper | 12,979 | 0.83 | +33 | -14 | -14 | -5 | doesn, sever, faire, mundo, brill |
| T5 | 9,435 | 0.84 | +16 | n/a | -8 | -23 | doesn, faire, seine, monde, temps |
| CodeParrot | 3,354 | 0.32 | +68 | n/a | -43 | -55 | django, tensor, lambda, headers, prefix |
| CodeGen | 17,074 | 0.89 | +35 | +30 | -7 | -16 | sever, doesn, franc, neuro, georg |
| Qwen 3.6/4 | 16,699 | 0.84 | +59 | +19 | -9 | -18 | undefined, sever, unsigned, doesn, padding |
| Inkling 2 mini | 6,792 | 0.54 | +59 | -12 | -16 | -77 | faire, valor, mundo, contra, nacional |

The probe chart is a sanity check, not a measurement: the word sets are
small and hand-picked, and general tech words in the code set (`python`,
`kernel`, `buffer`) give GPT-2 a +35 code score although it wasn't trained
on code.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/bench_probes_dark.svg">
  <img alt="Probe scores per tokenizer for code, fiction, encyclopedic and casual web word sets. BERT, DistilBERT and ALBERT score about +65 on fiction. CodeParrot, Qwen and Inkling score +59 to +68 on code. Every tokenizer scores below zero on casual web words, Inkling lowest at -77." src="../figures/bench_probes.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/bench_similarity_dark.svg">
  <img alt="Heatmap of pairwise merge-order similarity. BERT, DistilBERT and ALBERT form one block (0.98 to 1.00); GPT-2 and CodeGen are identical (1.00) and close to Qwen (0.92); CodeParrot is least like the rest (0.27 to 0.60)." src="../figures/bench_similarity.svg" width="640">
</picture>

What the comparison shows:

- **Shared tokenizers show up as identical rows.** DistilBERT reuses
  BERT's tokenizer and CodeGen reuses GPT-2's, so their scores match
  exactly and their similarity is 1.00.
- **Training mix shows up as probe scores.** The BERT family is the only
  one strongly positive on fiction (BookCorpus) and encyclopedic words
  (Wikipedia). CodeParrot (trained only on Python), Qwen and Inkling score
  highest on code. Every tokenizer is negative on casual web words, which
  partly reflects `wordfreq`'s own lean toward social and subtitle text.
- **Qwen's learning order is closest to GPT-2's** (0.92), more than to any
  other tokenizer here. Inkling is far from all of them (0.47 to 0.70) and
  from plain English (alignment 0.54), consistent with a mostly
  non-English or code-heavy corpus.

Caveats: a probe score only counts words that clear the filters, so
coverage varies (T5 and CodeParrot have no fiction words; the script
prints coverage per tokenizer). `doesn` tops several lists for a mechanical reason:
tokenizers split `doesn't` into `doesn` + `'t` and learn `doesn` early,
while `wordfreq` counts `doesn't` as one word (Zipf 5.5) and rates `doesn`
alone as rare (3.2). RoBERTa has all of GPT-2's tokens but
renumbered (`python vocab_overlap.py gpt2 roberta`: 2 of 50,257 at the same
id), so its ids aren't GPT-2's merge order; its column reads as a corpus
signal (2018 news: `kavanaugh`, `pyongyang`) but isn't strictly comparable
to the others. The similarity scores have no null baseline: how alike two
unrelated English tokenizers would be by chance isn't measured.
