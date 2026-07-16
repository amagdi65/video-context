# Meeting Video → Named, Verified Transcript

Turn a meeting recording into:

- **Context** — summary, topics, action items.
- **Who said what** — every utterance mapped to a **real speaker name** (not "Speaker 1"), with a **timestamp**.
- **Multilingual transcript** — including videos that mix languages (e.g. Arabic + English).

Every name and edit carries **confidence + evidence**, and anything the system isn't sure about is
flagged `needs_review` instead of guessed — the whole design is built to *not* hallucinate.

## How speaker names are found (three independent sources, cross-checked)

1. **Visual** — Gemini watches the video and reads the active speaker's on-screen **name tile**.
2. **Transcript** — self-introductions ("I'm Alice") and address cues ("thanks, Dana").
3. **Roster** — an optional attendee list.

Each diarization cluster is mapped to a name by **weighted voting** across those signals, plus
**process-of-elimination** for the leftover speaker. A mapping that isn't confident stays
`needs_review` — it is never guessed.

## Run (single command)

```bash
cp .env.example .env        # fill in GOOGLE_API_KEY and DEEPGRAM_API_KEY
docker compose up --build
```

Open **http://localhost:8000**, upload a video (optionally paste a roster), and watch the live
tracker. When it finishes, the page shows the context, the named speakers, and the full transcript
with timestamps. Uploads persist in `./data`, results in `./jobs`.

> Requires Docker. The only host dependency is Docker itself — `ffmpeg` and all Python deps are in
> the image.

## Test it

- **Any meeting video** works — upload it through the UI at http://localhost:8000.
- Watch the tracker advance through the 10 stages; a finished job shows speakers with confidence
  scores and a `needs_review` flag on anything uncertain.
- To exercise long-video handling on a short clip, lower `ASR_CHUNK_MINUTES` and `CHUNK_MINUTES`
  in `.env` so even a few-minute video is split into multiple chunks/windows.

## Configuration (`.env`)

| Key | Purpose | Default |
|-----|---------|---------|
| `GOOGLE_API_KEY` | Gemini — reads name tiles, context, refinement | **required** |
| `DEEPGRAM_API_KEY` | Deepgram — ASR + diarization | **required** |
| `LLM_MODEL` | swap the LLM by string | `google_genai:gemini-2.5-flash` |
| `ASR_MODEL` | ASR model | `deepgram:nova-3` |
| `ASR_LANGUAGE` | transcription language(s) — see below | `multi` |
| `ASR_CHUNK_MINUTES` | audio chunk size for reliable long-file ASR | `5` |
| `CHUNK_MINUTES` | video window size for on-screen name reading | `20` |
| `NAME_CONFIDENT_THRESHOLD`, `MIN_VOTE_SHARE`, `MAX_VERIFY_RETRIES` | naming/verification tuning | see file |

**`ASR_LANGUAGE`** controls how the audio is transcribed:

- `multi` — code-switches across European languages (English, Spanish, French, German, …).
- a single code like `ar` or `en` — best when the whole meeting is that language.
- a **candidate list** like `ar,en` — each chunk is transcribed in every listed language and the
  **highest-confidence** result is kept. Use this for meetings that mix, e.g., Arabic and English:
  Deepgram's own language auto-detect mislabels some audio, but transcript confidence reliably
  picks the right language per chunk. (Costs one ASR call per candidate per chunk.)

Switching the LLM to Claude is one line: `LLM_MODEL=anthropic:claude-opus-4-8` (+ `ANTHROPIC_API_KEY`).

## Built for long videos, resilience, and correctness

- **Long audio (hours):** Deepgram's synchronous API stalls on large requests, so `s2` splits the
  audio into `ASR_CHUNK_MINUTES` chunks, transcribes each, and stitches them. Diarization runs per
  chunk; speakers are re-unified across chunks by the real **name** each earns from the tiles.
- **Long video:** `s3` reads on-screen names in `CHUNK_MINUTES` windows, each re-encoded to a light
  1-fps 720p clip (exactly the frames Gemini samples) so uploads stay small and fast.
- **Won't hang:** every ASR / LLM / upload call runs under a hard wall-clock timeout plus
  retry-with-backoff; a call that stalls at the socket is abandoned and retried instead of freezing
  the job.
- **Won't lose work:** each stage checkpoints its output to the job folder, so an interrupted job
  **resumes** from where it stopped instead of restarting.
- **Won't show wrong results:** uncertain speaker→name mappings and low-confidence / silent /
  repeated transcript spans are flagged `needs_review`, never fabricated.
- **Queue:** uploads go to a SQLite-backed FIFO with a single worker, so many long videos process
  one at a time (no memory or rate-limit blowups) and survive restarts.

## Pipeline (each stage checkpoints to the job folder; re-runs resume)

```
s1_ingest  →  s2_asr (Deepgram)  →  s3_visual_names (Gemini)  →  s3b_transcript_names
    →  s4_align (drift-tolerant offset)  →  s5_fuse (weighted voting)
    →  s6_verify_speakers (gate + elimination)  →  s7_context
    →  s8_refine (hallucination-guarded)  →  s9_assemble
```

Run from the CLI instead of the UI:

```bash
docker compose run --rm -v /path/to/meeting.mp4:/app/input.mp4:ro app python main.py /app/input.mp4
# result: jobs/input/result.json
```
