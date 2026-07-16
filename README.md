# Meeting Video → Named Transcript

Give it a meeting recording, get back:

- **Who said what** — real speaker names (read from on-screen name tiles), with timestamps.
- **Context** — summary, topics, action items.
- **Any language** — full transcript, with a one-click **English translation** toggle.

It never makes names up: anything it isn't sure about is marked `needs_review`.

## Use it (one command)

```bash
cp .env.example .env          # add your GOOGLE_API_KEY and DEEPGRAM_API_KEY
docker compose up --build
```

Then open **http://localhost:8000**:

1. Upload a meeting video (optionally paste the attendee names).
2. Watch the live progress tracker.
3. When it finishes, read the context, the named speakers, and the full transcript — use the
   **Show original / Show English** button to switch languages.

That's it. You only need Docker installed.

## Keys you need (`.env`)

| Key | For | Get it from |
|-----|-----|-------------|
| `GOOGLE_API_KEY` | reading on-screen names, summary, translation | ai.google.dev |
| `DEEPGRAM_API_KEY` | transcription + speaker separation | deepgram.com |

Handy optional settings (all have sensible defaults):

- `ASR_LANGUAGE` — `multi` (European mix), a single code like `ar`/`en`, or a candidate list like
  `ar,en` for meetings that mix Arabic and English (best guess is picked per chunk).
- `LLM_MODEL` — swap the AI model by string, e.g. `anthropic:claude-opus-4-8`.

## Run one file from the terminal (optional)

```bash
docker compose run --rm -v /path/to/meeting.mp4:/app/input.mp4:ro app python main.py /app/input.mp4
# result: jobs/input/result.json
```

---

<details>
<summary>How it works (short version)</summary>

Audio → Deepgram (transcript + who-spoke-when) · Video → Gemini (reads name tiles) · the two are
matched by **voting + elimination** so each speaker gets a real name. Long videos are split into
chunks, every step retries on failure and checkpoints to disk (so it resumes, never restarts), and
uploads are queued one at a time. Stages: `ingest → asr → visual names → transcript names → align →
fuse → verify → context → refine → translate → assemble`.
</details>
