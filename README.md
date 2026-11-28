# EU STT benchmark for voice agents

Which speech-to-text (STT) model should a European voice agent use? We streamed 900 sentences in
German, French, English, Italian, Spanish and Dutch through 11 real-time STT models as live
calls, clean and over a phone line, one call at a time and eight at once: **29,700 calls** in
total. For each model we measured three things a voice agent pays for: mistakes, waiting time
and price.

This repository holds the harness that ran it, the exact configs, and the results. You can
re-run the benchmark, or point the same harness at your own recordings.

Interactive results: **[link to the results page, coming]** · Run: 24–26 November 2026 ·
Server: Frankfurt (eu-central-1), each vendor's EU endpoint where one exists.

## Results

Phone-line audio (8 kHz, Twilio-style codec), one call at a time, all six languages pooled.
Sorted by meaning errors.

| Model | Meaning errors | Word errors | Latency p50 | Latency p95 | List price / hour |
|---|---:|---:|---:|---:|---:|
| Google Chirp 3 | 1.97% | 3.23% | 1,596 ms | 1,821 ms | $0.96 |
| Google Gemini Live | 2.01% | 3.31% | 583 ms | 1,442 ms | ≈ $0.54 * |
| AssemblyAI Universal-3.6 Pro | 2.05% | 3.31% | 475 ms | 714 ms | $0.45 |
| Soniox v6 | 2.65% | 4.05% | 255 ms | 312 ms | $0.12 |
| Speechmatics (Linden 1) | 2.80% | 4.46% | 365 ms | 969 ms | $0.30 |
| ElevenLabs Scribe v2 Realtime | 2.99% | 4.78% | 360 ms | 386 ms | $0.22 |
| Microsoft Azure Speech | 5.11% | 7.08% | 706 ms | 1,001 ms | $1.00 |
| Amazon Transcribe | 5.73% | 7.41% | 571 ms | 707 ms | $0.60 |
| Deepgram Nova-3 | 6.02% | 8.06% | 153 ms | 284 ms | $0.46 |
| Deepgram Nova-3 multilingual | 8.68% | 11.18% | 169 ms | 324 ms | $0.55 |
| Gladia Solaria-1 | 9.35% | 11.13% | 553 ms | 964 ms | $0.76 |

\* Gemini Live bills by tokens; this is Google's own per-minute estimate.

- **No single winner.** Chirp 3, Gemini Live and AssemblyAI make the fewest meaning errors;
  Deepgram answers fastest. Soniox and ElevenLabs Scribe are the only models under 3% meaning
  errors *and* half a second at p95, and they are among the cheapest.
- **French is the hardest language** for almost every model.
- **Eight calls at once** changed little: every model finished at least 99.5% of calls.

Every number, per model, language, audio type and load level, is in
[`results/eu-2026-11/`](results/eu-2026-11/) (`vendors.csv`, `languages.csv`, `combined.json`).

### What the columns mean

- **Meaning errors (semantic WER):** share of words with a mistake that changes what was said,
  judged by Claude Sonnet 5.5 with the Pipecat semantic-WER prompt (a multilingual version for
  non-English). "August 15th" for "15 August" is not an error here.
- **Word errors (WER):** plain word error rate after per-language normalisation.
- **Latency:** from the moment the speaker stops (a fixed Silero VAD label on the audio) to the
  final transcript arriving. It includes the model deciding the sentence is over. Your agent's
  LLM and voice come on top.
- **Price:** published pay-as-you-go list price for real-time streaming, checked 5–24 November
  2026. Each model config records its `price.source` and `price.checked`. Streaming models bill
  all audio sent, silence included; volume discounts are not applied.

## Read before you rely on it

- **This is read speech from a public dataset.** FLEURS sentences are read aloud by volunteers.
  Real calls have noise, accents, crosstalk and hesitation, so production error rates will be
  higher. FLEURS is public, and many models are trained on public data like it, which can make
  scores here look better than on your calls. Test on your own audio (below).
- **Default settings.** Every model ran through its Pipecat integration as it ships: no custom
  vocabulary, no keyword boosting, no tuned endpointing, one fixed language per call.
- **Gladia loses the end of some sentences** over a phone line (2.1% of its calls lost the last
  three or more words, against at most 7 calls for any other model). Most of its errors are
  misheard and extra words, though.
- **Deepgram sometimes answers early**: 71 Nova-3 and 101 multilingual calls returned a final
  before the speaker finished. Excluding them moves latency by 3 ms or less.
- **Not tested:** background noise, accents, overlapping speech, code-switching, interruptions,
  spelled-out emails and order numbers.

## Run it on your own audio

The most useful benchmark is the one on your calls. The harness takes a folder of recordings
with reference transcripts and runs the same pipeline: clean and phone-line audio, real-time
streaming, latency, WER and (optionally) meaning errors.

**With a coding agent.** Open this repo in Claude Code (or any coding agent) and paste:

> Set up this benchmark for my audio in `<path to folder>`. Each file has a reference transcript
> in `<where the transcripts are>`. Write the local dataset config and manifest, import it, and
> run it on `<models you want>` for `<languages>`. Show me the projected cost before spending
> anything.

**By hand:**

1. Install (Python 3.12, [uv](https://docs.astral.sh/uv/)):
   ```bash
   uv sync --extra pipecat --extra judge --extra vendors --group dev
   cp .env.example .env        # add keys only for the vendors you will run
   ```
2. Write a manifest, one JSON line per recording (paths relative to the folder):
   ```json
   {"id": "call-001", "audio": "audio/call-001.wav", "reference": "I'd like to move my appointment to Friday.", "lang": "en"}
   ```
3. Write a dataset config, e.g. `configs/datasets/my-calls.yaml`:
   ```yaml
   name: my-calls
   source: local
   local: {root: /path/to/my-calls, manifest: manifest.jsonl}
   conditions: [native, twilio-eu]      # clean and phone line
   level: {rms_dbfs: -23, peak_dbfs: -1}
   split: private
   reference_origin: human
   stop_secs: 0.2
   ```
4. Import, then copy `configs/runs/eu-full.yaml` to your own run config, set `dataset:` to
   `data/my-calls` and pick your models:
   ```bash
   uv run asr-bench dataset import configs/datasets/my-calls.yaml
   uv run asr-bench run configs/runs/my-run.yaml          # prints the projected cost, spends nothing
   uv run asr-bench run configs/runs/my-run.yaml --yes    # runs it
   uv run asr-bench score <run_id> --db results/my.sqlite                  # word errors, free
   uv run asr-bench score <run_id> --db results/my.sqlite --judge --yes    # meaning errors, paid
   uv run asr-bench report <run_id> --db results/my.sqlite
   ```

**Where your audio goes.** Your recordings are sent only to the STT vendors you choose to run.
With `--judge`, the reference and transcript text (not audio) is sent to the Anthropic API.
Leave `--judge` off and scoring stays on your machine. Keys live only in `.env`.

Trust latency numbers only from a non-burstable Linux server in the region your agent runs in,
after `uv run asr-bench calibrate` passes there.

## Reproduce this benchmark

```bash
uv sync --extra pipecat --extra judge --extra vendors --group dev
uv run asr-bench dataset import configs/datasets/eu-fleurs6.yaml   # 900 FLEURS sentences, pinned revision
uv run asr-bench calibrate                                         # harness overhead check
uv run asr-bench run configs/runs/eu-full.yaml                     # projection; add --yes to spend (~$70)
```

The full CLI (scoring, retries, failure attribution, run alerts, verification) is described in
[`docs/harness.md`](docs/harness.md). Vendor language coverage we checked is in
[`docs/language-coverage.md`](docs/language-coverage.md).

```bash
uv run pytest -q    # unit, mock-integration and golden-replay tests; free, no keys needed
```

## How it works

1. **Audio.** 150 sentences per language from FLEURS (CC BY 4.0, via the pinned Open ASR
   Leaderboard packaging), levelled to −23 dBFS, then passed through a Twilio-style G.711 chain
   for the phone-line condition.
2. **Streaming.** Each recording is sent in 20 ms chunks at real-time speed through the vendor's
   Pipecat STT service, exactly as a voice agent would. Models run interleaved on the same
   server, so a network blip hits everyone.
3. **Timing.** The end of speech is labelled once per recording with Silero VAD, so latency is
   measured from the same point for every model.
4. **Scoring.** Plain WER with per-language normalisation (numbers, decimals, years, compounds),
   then the LLM judge for meaning errors. Failed calls are attributed to the vendor, the
   harness/network or the clip; harness failures were re-run.

## Layout

`src/asr_bench/`: `adapters/` (Pipecat service adapter and others), `datasets/` (import,
conditions, manifest), `pipeline/` (pacing, VAD, session), `load/` (scheduler), `metrics/`
(normalisation, WER, latency, cost), `judge/` (semantic WER), `report/`, `cli.py`.
`configs/`: datasets, models (one file per vendor, with price and source), runs, judge.

## License and credits

Code: [BSD-2-Clause](LICENSE). Results data: CC BY 4.0.

Built on Pipecat's [stt-benchmark](https://github.com/pipecat-ai/stt-benchmark) (BSD-2-Clause),
whose semantic-WER judge we vendor in `src/asr_bench/judge/vendor/` and whose latency definition
we reuse. The Open ASR Leaderboard normaliser is vendored in `src/asr_bench/metrics/olb/`
(Apache-2.0). Both keep their own license files. Audio: Google FLEURS (CC BY 4.0).

Made by [Dograh](https://www.dograh.com), the open-source voice agent platform.
