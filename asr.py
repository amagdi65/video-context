import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from deepgram import DeepgramClient

from config import Config
from retry import with_retry

_ASR_TIMEOUT = 1200         # seconds; hard wall-clock cap per Deepgram call


def transcribe(audio_path: str, cfg: Config,
               on_progress: Callable[[int, int], None] | None = None) -> dict:
    provider, model = cfg.asr_model.split(":", 1)
    if provider != "deepgram":
        raise ValueError(f"unsupported ASR_MODEL: {cfg.asr_model} (only 'deepgram:*' is implemented)")
    client = DeepgramClient(api_key=cfg.deepgram_api_key)
    window = max(1, cfg.asr_chunk_minutes) * 60
    duration = _duration(audio_path)
    if duration <= window:
        return _map_response(
            _transcribe_clip(client, model, cfg.asr_language, audio_path, "deepgram.transcribe").model_dump())
    return _transcribe_chunked(client, model, cfg.asr_language, audio_path, duration, window, on_progress)


def _transcribe_chunked(client: DeepgramClient, model: str, language: str, audio_path: str,
                        duration: float, window: int,
                        on_progress: Callable[[int, int], None] | None) -> dict:
    """Deepgram's synchronous API stalls on large requests (and a multi-hour file always would), so
    split the audio into <window-minute chunks, transcribe each, and stitch. Diarization runs per
    chunk, so speaker ids are namespaced per chunk (chunk*1000+local) and unified later by the real
    name each cluster earns from the on-screen tiles (s5/s6). Timestamps shift to the full timeline."""
    words: list[dict] = []
    utterances: list[dict] = []
    total = math.ceil(duration / window)
    for index in range(total):
        start = index * window
        length = min(window, duration - start)
        clip = f"{audio_path}.part{index}.flac"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{start:.2f}", "-i", audio_path, "-t", f"{length:.2f}",
             "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", "-c:a", "flac", clip],
            check=True, capture_output=True,
        )
        try:
            if on_progress:
                on_progress(index + 1, total)
            response = _transcribe_clip(client, model, language, clip, f"deepgram.transcribe chunk {index}")
            mapped = _map_response(response.model_dump())
            words += [_shift(w, start, index) for w in mapped["words"]]
            utterances += [_shift(u, start, index) for u in mapped["utterances"]]
        finally:
            if os.path.exists(clip):
                os.remove(clip)
    return {"words": words, "utterances": utterances}


def _transcribe_clip(client: DeepgramClient, model: str, language: str, path: str, label: str):
    """Transcribe one clip. `language` may be a comma-list of candidate codes (e.g. "ar,en"): each
    is tried and the highest-confidence result wins. Deepgram's own auto-detect mislabels some
    audio (e.g. Arabic as English), but the transcript confidence reliably flags the wrong language,
    so confidence-picking across a small candidate set gets each chunk into the right language."""
    with open(path, "rb") as f:
        data = f.read()
    candidates = [c.strip() for c in language.split(",") if c.strip()] or ["multi"]
    if len(candidates) == 1:
        return _transcribe_one(client, model, candidates[0], data, label)

    best, best_conf = None, -1.0
    for lang in candidates:
        response = _transcribe_one(client, model, lang, data, f"{label} [{lang}]")
        conf = _confidence(response.model_dump())
        if conf > best_conf:
            best, best_conf = response, conf
    return best


def _transcribe_one(client: DeepgramClient, model: str, language: str, data: bytes, label: str):
    def _call():
        # "multi" code-switches across European languages; a fixed code like "ar"/"en" is best when
        # the clip is that language; "auto" asks Deepgram to detect (least reliable — see above).
        kwargs = dict(request=data, model=model, diarize=True, utterances=True, punctuate=True,
                      smart_format=True, request_options={"timeout_in_seconds": _ASR_TIMEOUT})
        if language == "auto":
            kwargs["detect_language"] = True
        else:
            kwargs["language"] = language
        return client.listen.v1.media.transcribe_file(**kwargs)

    def _guarded():
        # The SDK's own timeout can miss a stalled upload, so run the call in a thread and abandon
        # it after the cap; with_retry then re-attempts instead of the job hanging forever.
        executor = ThreadPoolExecutor(max_workers=1)
        try:
            return executor.submit(_call).result(timeout=_ASR_TIMEOUT)
        finally:
            executor.shutdown(wait=False)

    return with_retry(_guarded, label=label, tries=3)


def _confidence(data: dict) -> float:
    return data["results"]["channels"][0]["alternatives"][0].get("confidence", 0.0)


def _shift(record: dict, start: float, index: int) -> dict:
    """Move a per-chunk word/utterance onto the full timeline and namespace its speaker id."""
    return {**record, "start": record["start"] + start, "end": record["end"] + start,
            "speaker": index * 1000 + int(record.get("speaker") or 0)}


def _duration(path: str) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", path],
        check=True, capture_output=True, text=True,
    )
    return float(json.loads(result.stdout)["format"]["duration"])


def _map_response(data: dict) -> dict:
    alternative = data["results"]["channels"][0]["alternatives"][0]
    words = [_word(w) for w in alternative.get("words", [])]
    utterances = [_utterance(u) for u in (data["results"].get("utterances") or [])]
    return {"words": words, "utterances": utterances}


def _word(w: dict) -> dict:
    return {
        "text": w.get("punctuated_word") or w["word"],
        "start": w["start"],
        "end": w["end"],
        "confidence": w["confidence"],
        "speaker": w.get("speaker") or 0,
        "language": w.get("language") or "",
    }


def _utterance(u: dict) -> dict:
    languages = u.get("languages") or sorted({
        w.get("language") for w in u.get("words", []) if w.get("language")
    })
    return {
        "start": u["start"],
        "end": u["end"],
        "speaker": u.get("speaker") or 0,
        "text": u["transcript"],
        "languages": list(languages),
    }
