# Results per tokenizer

Each list is the extreme of `fingerprint.py`'s drift ranking at the defaults
(`--min-len 5 --min-zipf 3`). The known-answer cases (BERT, Whisper, T5,
GPT-2) are checks that the method recovers what was already documented, not
discoveries. Qwen and Inkling are the cases where the corpus isn't published.

**`bert`** (trained on Wikipedia + BookCorpus):

```
=== bert: overrepresented in training corpus ===
  glanced   sighed   nodded   leaned   frowned   whispered   shrugged   chuckled
```

That cluster of dialogue-tag verbs is BookCorpus (unpublished novels)
showing through — one of BERT's two documented training sources, recovered
here with no access to the actual training data.

**`whisper`** (trained on multilingual internet audio + transcripts):

```
=== whisper: overrepresented in training corpus ===
  faire   mundo   monde   ...alongside auf, sie (German) at looser filters
```

`faire`/`monde`/`temps` (French), `mundo` (Spanish) — genuine multilingual
leakage into an English-vocab tokenizer, consistent with Whisper's
documented multilingual training. Same pattern shows up in `t5` (`faire`,
`seine`, `monde`, `temps` — French, despite C4 being marketed as an
English corpus).

Notably, this finding is English-only: `faire` clears the default
`--min-zipf 3` cutoff on a score of 3.14 in `wordfreq`'s "en" set — real
signal (French leaking into "general English" web text), but a thin margin.
Raise the threshold to 3.2 and the finding breaks: `faire` drops below the
cutoff and disappears from the list entirely, along with the rest of the
French/Spanish words above.

**`gpt2`** (trained on WebText, curated external articles linked from Reddit):

```
=== gpt2: overrepresented in training corpus ===
  harass   spokeswoman   infect   bytes   subsection   marketable
```

News/tech-article register — plausible for WebText's curated-links
character, though noisier and less immediately obvious than the BERT and
multilingual findings above. Note this list, not the "underrepresented"
one: the underrepresented list (`didnt`, `fuckin`, `congratulations`,
`grandma`) looks tempting as a Reddit-slang finding at first glance, but
it means the *opposite* — those words are common in `wordfreq`'s general
baseline (which itself blends in Reddit comments, Twitter, and movie
subtitles) but comparatively *rare* in GPT-2's own curated corpus. Getting
this direction backwards was a real mistake made while building this
tool — worth flagging since it's an easy one to make.

**`qwen`** (Qwen 3.6 and Qwen 4, which ship an identical tokenizer; the
training corpus is not published):

```
=== qwen: overrepresented in training corpus ===
  undefined   unsigned   padding   headers   cursor   django   permissions
  dataset   inline   redirect   runtime   selector   schema   lambda   timeout
```

Almost the whole top of the list is programming vocabulary, learned within
the first ~2,500 words, which points to a code-heavy pretraining mix.

**`inkling`** (Inkling 2 mini; training corpus not published):

```
=== inkling: overrepresented in training corpus ===
  faire   valor   mundo   contra   nacional   della   dataset   brasil
  saber   pandas   infer   neuro   centro   monde
=== inkling: underrepresented in training corpus ===
  funny   crazy   nobody   wedding   literally   weird   stadium   troops
```

Romance-language words (French, Spanish, Portuguese, Italian) and
data-science terms were learned early; everyday conversation, sports and
news vocabulary came late. Only 6,792 English words clear the filters,
against 16,699 for Qwen, so English is a smaller share of the vocabulary.
Its size (199,998 tokens) and split pattern resemble OpenAI's `o200k_base`,
but it is a different tokenizer: 79,698 tokens are shared and 257 sit at
the same id. Its merge list has several split paths per token, but 99.95%
of tokens can be built from two lower-id tokens, so id order is still a
valid merge order.

Run `--outliers <file>` on any text sample and you get the same signal
applied to a passage instead of the whole vocabulary — e.g. a piece of
narrative fiction checked against `bert` will surface exactly the
`glanced`/`sighed`-style verbs above as its most "native" words, while an
encyclopedic paragraph won't.

```
$ python fingerprint.py bert --outliers narrative.txt --top 5
=== bert: text words most OVERrepresented in its training corpus ===
  glanced   sighed   nodded   leaned   frowned

$ python fingerprint.py bert --outliers encyclopedic.txt --top 5
=== bert: text words most OVERrepresented in its training corpus ===
  membrane   occurs   mitochondrial   organism   signaling
```

Same tokenizer, same fingerprint — different text, different overlap.
The narrative sample (dialogue-tag verbs: *glanced, sighed, nodded,
leaned, frowned...*) lines up with BookCorpus; the encyclopedic one
(*membrane, mitochondrial, organism...*) barely registers against it —
no dialogue-tag words appear at all, because that register isn't what
BERT's training corpus over-learned.

## Reused tokenizers

`codegen` (`Salesforce/codegen-350M-mono`) looks like a second code-trained
comparison, but it's a trap: its vocab is byte-for-byte GPT-2's
(same 50,257 (token, id) pairs, plus 38 extra ids) — Salesforce fine-tuned on code without
retraining the tokenizer. Its fingerprint just re-recovers GPT-2's WebText signal
(`harass`/`spokeswoman`/`marketable`, above), not anything about code
training. Worth checking a candidate tokenizer's vocab for exact overlap with a known base
model before trusting its fingerprint as independent evidence.

`python vocab_overlap.py gpt2 codegen` shows it directly.
