# Harness reference

Everything the `asr-bench` CLI does, in detail. For the results and a quick start, see the [README](../README.md).

### Quick start

```bash
uv sync --extra pipecat --extra judge
cp .env.example .env                                   # keys for paid runs only
uv run asr-bench dataset import configs/datasets/pipecat-public.yaml --limit 20
uv run pytest -q                                       # unit + mock integration + golden replay
uv run asr-bench calibrate                             # harness overhead vs a fixed-delay mock
uv run asr-bench run configs/runs/tier0-mock.yaml      # free, local mock
uv run asr-bench score <run_id> --db results/tier0.sqlite
uv run asr-bench report <run_id> --db results/tier0.sqlite
uv run asr-bench verify <run_id> --db results/tier0.sqlite
```

Paid runs print a projected cost and refuse to start without `--yes`; `max_usd` in the run
config also stops scheduling once actual spend passes it.

```bash
uv run asr-bench retry-failed <run_id>           # re-send failed sessions (timeouts, 5xx, 429, drops)
uv run asr-bench score <run_id> --judge          # semantic WER: prints judge projection, needs --yes
```

`retry-failed` adds new attempts to the same run, using the stored model config. The report
then shows completion on the latest attempt and **first-try completion** beside it, so a vendor
outage stays visible as a reliability number while WER and latency use real answers. Retries
create a new `score_id`; re-run `score` and `report` afterwards.

`score --judge` projects the judge cost from `configs/judge.yaml` (or from the last measured
pass in `results/judge-cost.json`), refuses above `--judge-max-usd`, and sends one
`max_tokens=0` preflight request before writing anything, so a missing key or an empty credit
balance fails with a plain message and no partial score.

#### Watch a long run (Telegram alerts)

`asr-bench watch` follows the newest run of a config (or `--run-id`), then its
`score --judge` step, and tells you on Telegram when a vendor starts failing or spend
climbs. It only reads (SQLite `mode=ro`, reopened every poll); it never stops the run or
the machine. Put `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env` (without them,
alerts go only to the log). Messages carry vendor names, counts, error classes, costs and
a short error snippet scrubbed of keys, tokens and URL query strings; never transcripts.

Alerts (sent at once; an ongoing problem is repeated at most every 30 min, an end is
sent as "ok again"; cost thresholds once each):

| alert | default |
|---|---|
| vendor consecutive errors | 5 in a row (`--consecutive`) |
| vendor error rate | > 10 % of its last 50 sessions, once 20 are in (`--error-rate`, `--window`) |
| auth (401/403, bad key) / payment (402, credit, quota, trial disabled) | any one |
| 429 burst | 5 within 10 min (`--burst-429`, `--burst-min`) |
| run cost | 50 / 80 / 95 % of the run's `max_usd` |
| vendor cost over projection | > 25 % over its projected share so far (needs the dataset on the machine) |
| run process gone | `asr-bench run <config>` exited before the run is `done` |
| no progress | no new session for 15 min (`--stall-min`) |
| disk / loop lag | free < 2 GB (`--disk-gb`); median loop lag > 50 ms (`--lag-ms`) |
| judge cost | 50 / 80 / 95 % of `--judge-max-usd` (from `judge-status-<run_id>.json`) |
| judge errors | credit/billing, 401, batch expired/errored: any one; 429, overloaded/5xx, invalid JSON: 5 in 15 min |
| judge pass | failed, or `asr-bench score` exited without finishing |
| overall budget | vendors + judge + judge gate passes 80 / 95 % of `--budget-usd` |

Plus a START message, a DIGEST every 2 h (`--digest-h`), FINISHED when the run ends and
JUDGE FINISHED when its scoring ends (the watcher then exits; `--no-judge` exits at the
run's end, and it gives up after `--score-wait-h` 24 h if no scoring starts).
`score --judge` writes `results/judge-status-<run_id>.json` (state, spend vs cap, items,
batches, failures) for the watcher; judge-gate spend comes from `results/judge-gate/*.json`
written after the run started.

On the server (start the run first; or start the watcher first with `--new-only`):

```bash
cd ~/asr-bench
uv run asr-bench watch --config configs/runs/eu-full.yaml --once        # what it would send now
uv run asr-bench watch --test-telegram                                  # one test message
setsid nohup uv run asr-bench watch --config configs/runs/eu-full.yaml \
    > results/watch-eu-full.out 2>&1 < /dev/null &
tail -f results/watch-eu-full.log      # every message sent, plus send failures
pkill -f "asr-bench watch"             # stop the watcher only (never the run)
```

#### Who caused a failure

Sessions of all models are **interleaved** over the same wall-clock window (`interleave: true`,
default), so a network blip hits every vendor, not one vendor's slot. During the run, failed
sessions store vendor evidence (`session_evidence`: error text, HTTP status, WS close code,
request id), a `NetSampler` thread times TCP+TLS connects to every model host and a neutral host
every 5 s (`net_samples`), and an optional `control:` mock vendor with known behaviour takes ~5 %
of sessions (stored, never ranked). `score` (or `asr-bench attribute <run_id>`) then labels each
failure `vendor` / `harness_or_network` / `bad_clip` / `unknown` (rules and thresholds:
`src/asr_bench/attribution.py`). The report ranks on **penalized WER** (vendor failure = 100 %
error; harness, bad-clip and unknown samples dropped for every model) beside plain WER, and marks
the run INVALID when unknown > 1 % or the control vendor fails > 2 %. Runs recorded before this
feature report exactly as before.

### What is measured

| Mode | Headline | Definition |
|---|---|---|
| streaming | TTFS | receive time of the last final segment − speech end (Pipecat's definition) |
| streaming | finalize-ack | vendor's finalize acknowledgement − speech end |
| batch | utterance latency | response complete − speech end (includes the `stop_secs` VAD wait) |

`speech_end = stream_start + audio offset of the final VAD stop − stop_secs`. The offset comes
from the audio frame where Pipecat's Silero VAD fired, not from when its callback ran, so VAD
scheduling under load cannot move the anchor. The final stop is labelled once at import;
half the public samples contain internal pauses that produce earlier stops.

Two audio conditions per sample: `native` (16 kHz as published) and `tel8k` (anti-aliased
downsample to 8 kHz, approximating telephony).

### European languages

Language is a dimension like model and concurrency:

```bash
uv run asr-bench dataset import configs/datasets/olb-fleurs-smoke.yaml   # FLEURS de/fr/es, 50 each
uv run asr-bench run configs/runs/eu-smoke.yaml                          # projection; --yes to spend
```

* A model config with a `languages:` map (`{de: de, ...}` or `{"*": multi}`) is resolved once
  per dataset language; each language gets its own config_id and report row. Languages missing
  from the map are reported as **N/A**, never run, never counted as failures.
* Plain WER for non-English uses `ml-1` (numbers to words per language, decimal comma, years,
  phone digits, compounds merged). Each row also shows **OLB WER** (Open ASR Leaderboard counting,
  vendored verbatim, to reproduce published numbers) and **CER**. English scoring is unchanged.
* Audio conditions: `twilio-eu` (G.711 A-law then μ-law, what an EU call through Twilio
  sounds like), `mobile-twilio` (AMR-NB first) and `wideband` (AMR-WB 16 kHz). The AMR ones need
  an ffmpeg with `libopencore_amrnb` and `libvo_amrwbenc` (`ASR_BENCH_FFMPEG`).
* `region:` and `netcheck_also:` in a model config record which endpoint (EU or US) was measured.
* Non-English transcripts use a multilingual judge (`src/asr_bench/judge/multilingual.py`), checked per language against `data/judge_gate/` with `asr-bench judge-gate`.

### Trust the numbers only when

* `calibrate` passes on that machine (error P95 ≤ 5 ms, loop lag P99 ≤ 5 ms at every level);
* the run card says *valid* (loop lag and row-count checks);
* it ran on a non-burstable Linux instance in the production region, not a laptop.

### Layout

`src/asr_bench/`: `adapters/` (mock, OpenAI-compatible batch, chat-audio, Deepgram WS),
`datasets/` (import, manifest, audio), `pipeline/` (pacing, VAD, session, precise loop),
`load/` (open-loop scheduler, sysmon), `metrics/` (normalize, WER, latency, stats, cost),
`judge/` (Pipecat semantic-WER judge vendored verbatim), `report/` (aggregate, HTML,
verify, calibrate), `runner.py`, `scoring.py`, `storage.py`, `cli.py`.

Attribution: Pipecat stt-benchmark (BSD-2-Clause) for the judge and methodology; public data
`pipecat-ai/stt-benchmark-data` (CC-BY-4.0); Open ASR Leaderboard normalizer (Apache-2.0).
