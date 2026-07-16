import json
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from google import genai
from google.genai import types

import progress
from artifacts import MANIFEST, VISUAL
from models import VisualHit
from retry import with_retry

_PROMPT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "prompts", "visual_names.txt")
_FPS = 1                 # names/highlights are near-static; 1 fps keeps token cost sane on long video
_CLIP_HEIGHT = 720       # on-screen name tiles read fine at 720p; keeps the upload small + reliable
_UPLOAD_TIMEOUT = 300    # seconds; abandon a stalled Files-API upload so with_retry re-attempts
_ANALYZE_TIMEOUT = 300   # seconds; abandon a stalled generate_content call the same way


def _guard(fn, timeout: int):
    """Run a blocking network call with a hard wall-clock cap: an SDK that hangs at the socket
    (not raising) would otherwise stall the whole job forever. On timeout, TimeoutError propagates
    to with_retry, which re-attempts."""
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        return executor.submit(fn).result(timeout=timeout)
    finally:
        executor.shutdown(wait=False)


def _model(cfg) -> str:
    if cfg.llm_model.startswith("google_genai:"):
        return cfg.llm_model.split(":", 1)[1]
    return "gemini-2.5-flash"          # native video needs Gemini regardless of the text LLM


def _slice(video: str, start: float, length: float, out: str) -> None:
    """Cut one window as a light 1-fps 720p clip. Gemini samples video at ~1 fps and only needs to
    read the (static) name tiles, so a full-res 24-fps clip uploads hundreds of MB the model just
    discards — and a large upload stalls on a slow/free-tier link (the same failure mode as ASR).
    Re-encoding to exactly the frames Gemini consumes keeps the upload small and reliable with no
    loss of the information the model actually uses. Audio is dropped; slices stay 0-based."""
    subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{start:.2f}", "-i", video, "-t", f"{length:.2f}", "-an",
         "-r", str(_FPS), "-vf", f"scale=-2:{_CLIP_HEIGHT}",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "30", out],
        capture_output=True, check=True,
    )


def _upload(client: genai.Client, path: str):
    f = client.files.upload(file=path)
    while f.state and f.state.name == "PROCESSING":
        time.sleep(2)
        f = client.files.get(name=f.name)
    if not f.state or f.state.name != "ACTIVE":
        raise RuntimeError(f"Files API did not become ACTIVE: {f.state}")
    return f


def _analyze(client: genai.Client, model: str, file, prompt: str) -> list[dict]:
    part = types.Part(
        file_data=types.FileData(file_uri=file.uri, mime_type=file.mime_type),
        video_metadata=types.VideoMetadata(fps=_FPS),
    )
    resp = client.models.generate_content(
        model=model, contents=[part, prompt],
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0),
    )
    parsed = json.loads(resp.text)
    return parsed.get("spans", []) if isinstance(parsed, dict) else parsed   # may return a bare list


def run(job, cfg, llm) -> None:
    if job.has(VISUAL):
        return

    manifest = job.load(MANIFEST)
    video = manifest["video"]
    duration = float(manifest["duration_sec"])
    roster = manifest.get("roster", [])
    window = max(1, cfg.chunk_minutes) * 60

    prompt = open(_PROMPT_PATH, encoding="utf-8").read()
    if roster:
        prompt += "\n\nRoster (choose names ONLY from this list): " + ", ".join(roster)

    client = genai.Client(api_key=cfg.google_api_key)
    model = _model(cfg)

    total_windows = max(1, math.ceil(duration / window))
    visual: list[VisualHit] = []
    names: list[str] = []
    start, index = 0.0, 0
    while start < duration - 1.0:                 # sub-1s trailing window has nothing to read
        end = min(start + window, duration)
        clip = job.path(f"_clip_{index}.mp4")
        file = None
        try:
            progress.detail(job, f"window {index + 1}/{total_windows}: preparing clip")
            _slice(video, start, end - start, clip)
            progress.detail(job, f"window {index + 1}/{total_windows}: uploading")
            file = with_retry(lambda: _guard(lambda: _upload(client, clip), _UPLOAD_TIMEOUT),
                              label=f"upload window {index}")

            progress.detail(job, f"window {index + 1}/{total_windows}: analyzing")

            def _spans(f=file, length=end - start) -> list[dict]:
                spans = _guard(lambda: _analyze(client, model, f, prompt), _ANALYZE_TIMEOUT)
                ends = [s["end"] for s in spans if s.get("end") is not None]
                # intermittent Gemini failure mode: all spans collapse near t=0 → re-roll, don't trust it
                if length > 5 and ends and max(ends) < 2.0:
                    raise RuntimeError("degenerate window output (spans collapsed near t=0)")
                return spans

            spans = with_retry(_spans, label=f"gemini window {int(start)}-{int(end)}s")
            for span in spans:
                name = span.get("name")
                visual.append(VisualHit(span["start"] + start, span["end"] + start,
                                        name, span.get("confidence", 1.0)))
                if name and name not in names:
                    names.append(name)
        except Exception as exc:                  # a bad window degrades to a gap; job continues
            print(f"s3_visual_names: window {int(start)}-{int(end)}s failed after retries: {exc}")
        finally:
            if file is not None:
                try:
                    client.files.delete(name=file.name)
                except Exception:
                    pass
            if os.path.exists(clip):
                os.remove(clip)
        start += window
        index += 1

    job.save(VISUAL, {"visual": visual, "names": names})
