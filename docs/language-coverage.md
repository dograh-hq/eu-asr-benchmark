# Closed-API STT language coverage, 16 EU languages (verified 2026-11-10)

Source: each vendor's official language docs, fetched 2026-11-10 (some were firecrawl cache copies from 2026-11-08 to 11-10).
Y = listed. N = not listed. P = partial (preview, or only through a fallback or older model). ? = no per-language list is published.
S = streaming/realtime, B = batch/pre-recorded. If one row covers both modes, the vendor publishes a single list for both.

| Vendor / model | Mode | DE | FR | ES | IT | PT | NL | PL | EN | CS | DA | SV | NO | FI | RO | HU | EL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Deepgram Nova-3 (multi + monolingual) | S+B | Y | Y | Y | Y | Y (pt-BR, pt-PT) | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y |
| Deepgram Flux (flux-general-multi) | S only | Y | Y | Y | Y | Y | Y | N | Y | N | N | N | N | N | N | N | N |
| Soniox STT (v6, one model for RT + async) | S+B | Y | Y | Y | Y | Y (pt only) | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y |
| Speechmatics (Enhanced/Standard; Melia 1 multilingual) | S+B | Y | Y | Y | Y | Y (global pt, PT+BR) | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y |
| AssemblyAI Universal-3.6 Pro Realtime (32 langs) | S | Y | Y | Y | Y | Y | Y | N | Y | N | Y | Y | Y | Y | Y | N | N |
| AssemblyAI Universal-3.5 Pro Realtime (18) | S | Y | Y | Y | Y | Y | Y | N | Y | N | Y | Y | Y | Y | N | N | N |
| AssemblyAI Universal-Streaming Multilingual | S | Y | Y | Y | Y | Y | N | N | Y | N | N | N | N | N | N | N | N |
| AssemblyAI batch (U-3.5 Pro; U-2 fallback, 99 langs) | B | Y | Y | Y | Y | Y (dialects auto) | Y | P (U-2) | Y | P (U-2) | Y | Y | Y | Y | P (U-3.6 Preview / U-2) | P (U-2) | P (U-2) |
| ElevenLabs Scribe v2 / Scribe v2 Realtime | S+B | Y | Y | Y | Y | Y (por) | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y |
| Gladia Solaria-1 | S+B | Y | Y | Y | Y | Y (pt) | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y |
| Gladia Solaria-3 | S+B | Y | Y | Y | Y | N | N | N | Y | N | N | N | N | N | N | N | N |
| Google Cloud STT Chirp 3 | S+B | Y | Y | Y | Y | Y (pt-BR + pt-PT GA) | Y | Y | Y | P (Preview) | Y | Y | P (Preview) | Y | Y | P (Preview) | Y |
| Azure Speech (real-time, batch, fast) | S+B | Y | Y | Y | Y | Y (pt-BR + pt-PT) | Y | Y | Y | Y | Y | Y | Y (nb-NO) | Y | Y | Y | Y |
| Azure MAI-Transcribe-1.5 / -2 | B only (Fast Transcription `enhancedMode`) | Y | Y | Y | Y | Y (pt) | Y | Y | Y | Y | Y | Y | Y (nb) | Y | Y | Y | Y |
| Amazon Transcribe | B | Y | Y | Y | Y | Y (pt-PT + pt-BR) | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y |
| Amazon Transcribe | S | Y | Y | Y | Y | Y (pt-PT + pt-BR) | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y* | Y |
| OpenAI gpt-transcribe (B) / gpt-live-transcribe (S) | S+B | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Google Gemini Live API (input transcription) | S only | Y | Y | Y | Y | Y (pt-BR + pt-PT) | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y |
| Mistral Voxtral Mini Transcribe Realtime 3 (Public Preview) | S | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Mistral Voxtral Realtime / Transcribe V2 (26-02, 13 langs) | S / B | Y | Y | Y | Y | Y | Y | N | Y | N | N | N | N | N | N | N | N |
| Cartesia Ink 2 (and ink-preview) | S | N | Y | Y | N | N | N | N | Y | N | N | N | N | N | N | N | N |
| Cartesia ink-whisper (older model) | S+B | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y |
| Reson8 (realtime + prerecorded) | S+B | Y | Y | Y | Y | Y | Y | Y | Y | N | N | Y | N | N | N | N | N |

\* Amazon: Hungarian streaming is marked `streaming*`, which means not available in af-south-1, ap-northeast-1, ap-southeast-5, ap-southeast-7 and cn-northwest-1. No EU region is affected. For all 16 languages the batch and streaming lists match. They differ only for other languages, such as Estonian et-EE, Maltese and Mongolian, which are batch only.

## EU data-residency endpoints

| Vendor | EU endpoint | Status |
|---|---|---|
| Deepgram | `api.eu.deepgram.com` (STT, TTS, Voice Agent) | documented |
| Soniox | `api.eu.soniox.com`, `stt-rt.eu.soniox.com` (EU project region) | documented |
| Speechmatics | `eu1.asr.api.speechmatics.com` (batch), `eu.rt.speechmatics.com` (RT) | documented |
| AssemblyAI | `api.eu.assemblyai.com`, `wss://streaming.eu.assemblyai.com/v3/ws` | documented |
| ElevenLabs | `api.eu.residency.elevenlabs.io`. EU-only processing needs Zero Retention Mode. | documented |
| Gladia | not found in the docs I fetched | ? |
| Google Chirp 3 | `eu` multi-region, GA | documented |
| Azure Speech | EU Azure regions. MAI-Transcribe region list sits on the regions page under the llmspeech tab, which I did not check. | partial |
| Amazon Transcribe | EU AWS regions (endpoints page not re-fetched) | not verified this session |
| OpenAI | `eu.api.openai.com` (EEA + CH). Covers /v1/audio/transcriptions and /v1/realtime/transcription_sessions. Needs eligibility approval and a 10% uplift. | documented |
| Gemini Live (Developer API) | none documented on the Live page | ? |
| Mistral | `api.eu.mistral.ai` regional inference. 1.1x price. Models vary by region. | documented |
| Cartesia | EU regional deployment, Enterprise only | documented |
| Reson8 | not checked | ? |

## Sources
- Deepgram: https://developers.deepgram.com/docs/models-languages-overview ; https://developers.deepgram.com/reference/custom-endpoints
- Soniox: https://docs.soniox.com/stt/concepts/supported-languages ; https://docs.soniox.com/data-residency
- Speechmatics: https://docs.speechmatics.com/speech-to-text/languages ; https://docs.speechmatics.com/get-started/authentication
- AssemblyAI: https://www.assemblyai.com/docs/pre-recorded-audio/supported-languages ; https://www.assemblyai.com/docs/streaming/select-the-speech-model ; https://www.assemblyai.com/docs/getting-started/models ; https://www.assemblyai.com/docs/pre-recorded-audio/select-the-region ; https://www.assemblyai.com/docs/streaming/endpoints-and-data-zones
- ElevenLabs: https://elevenlabs.io/docs/overview/capabilities/speech-to-text ; https://elevenlabs.io/docs/overview/models (states Scribe v2 Realtime has the "same features, languages, pricing, and API as Scribe v2") ; https://elevenlabs.io/docs/overview/administration/data-residency
- Gladia: https://docs.gladia.io/chapters/language/supported-languages
- Google Chirp 3: https://docs.cloud.google.com/speech-to-text/docs/models/chirp-3
- Azure: https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=stt ; https://learn.microsoft.com/en-us/azure/ai-services/speech-service/mai-transcribe
- Amazon: https://docs.aws.amazon.com/transcribe/latest/dg/supported-languages.html
- OpenAI: https://developers.openai.com/api/docs/guides/speech-to-text ; https://developers.openai.com/api/docs/guides/realtime-transcription ; https://developers.openai.com/api/docs/guides/your-data
- Gemini Live: https://ai.google.dev/gemini-api/docs/live-api/capabilities#supported-languages (99 languages; applies to Gemini 3.8 Live, 3.1 Flash Live Preview and 2.5 Flash Live Preview)
- Mistral: https://docs.mistral.ai/studio/audio/specs-and-limits/languages (Voxtral 3 gives counts only: 50 file, 45 realtime) ; https://docs.mistral.ai/studio/audio/speech_to_text (V2 13-language list) ; https://docs.mistral.ai/inference/regional-inference
- Cartesia: https://docs.cartesia.ai/build-with-cartesia/stt/latest ; https://docs.cartesia.ai/build-with-cartesia/stt/older-models ; https://docs.cartesia.ai/enterprise/regional-endpoints
- Reson8: https://docs.reson8.dev/ (10 languages: nl, en, fr, fy, de, it, pl, pt, es, sv)

## Notes
- OpenAI dropped its explicit language list. gpt-transcribe and gpt-live-transcribe docs say only that the API "rejects unsupported" codes. whisper-1, now deprecated with timestamps ending 2027-02-26, points to the Whisper 98-language list, which I did not re-fetch.
- Mistral Voxtral 3 (released 2026-10-20, Public Preview) publishes language counts but no list. Only the previous 26-02 models list their 13 languages.
- AssemblyAI calls Universal-3.6 Pro "Preview" on the batch page and "Recommended" on the streaming page.
- Separate pt-PT and pt-BR codes: Google (Chirp 3, Gemini Live), Azure, Amazon and Deepgram Nova-3 monolingual. Single `pt` code: Speechmatics, Soniox, Gladia, ElevenLabs, AssemblyAI, Mistral, Reson8. AssemblyAI U-3.5 Pro says it recognizes European and Brazilian dialects automatically.
- Gladia's language table has columns for Solaria-1 and Solaria-3 but no streaming/batch split. Solaria-3 shows up in the pre-recorded quickstart.
