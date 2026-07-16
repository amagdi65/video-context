import asr
import progress
from artifacts import AUDIO, WORDS


def run(job, cfg, llm) -> None:
    if job.has(WORDS):
        return
    result = asr.transcribe(
        job.path(AUDIO), cfg,
        on_progress=lambda i, n: progress.detail(job, f"chunk {i}/{n}"),
    )
    job.save(WORDS, result)
