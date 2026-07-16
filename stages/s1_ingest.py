import json
import subprocess

from artifacts import AUDIO, MANIFEST, SOURCE


def run(job, cfg, llm) -> None:
    if job.has(MANIFEST) and job.has(AUDIO):   # need both; regenerate audio if it's missing
        return
    source = job.load(SOURCE)
    video = source["video"]
    audio_path = job.path(AUDIO)
    # 16 kHz mono FLAC: lossless (no ASR quality loss) but ~half the size of raw WAV, so uploading
    # a long meeting to the ASR API stays reliable — a raw WAV of a 1-2h meeting stalls the request.
    # 16-bit is essential: without -sample_fmt s16, FLAC defaults to 24-bit and doubles the size
    # (a 24-bit FLAC of a long meeting is as large as raw WAV and stalls the ASR upload).
    subprocess.run(
        ["ffmpeg", "-y", "-i", video, "-ac", "1", "-ar", "16000",
         "-sample_fmt", "s16", "-c:a", "flac", "-vn", audio_path],
        check=True,
    )
    job.save(MANIFEST, {
        "video": video,
        "duration_sec": _duration(video),
        "audio": AUDIO,
        "roster": source["roster"],
    })


def _duration(video: str) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", video],
        check=True, capture_output=True, text=True,
    )
    return float(json.loads(result.stdout)["format"]["duration"])
