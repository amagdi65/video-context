import time

from artifacts import PROGRESS

# Human-friendly stage labels for the tracker (keyed by stage module name).
LABELS = {
    "s1_ingest": "Extracting audio",
    "s2_asr": "Transcribing (Deepgram)",
    "s3_visual_names": "Reading on-screen names (Gemini)",
    "s3b_transcript_names": "Mining names from transcript",
    "s4_align": "Aligning audio/video",
    "s5_fuse": "Matching speakers to names",
    "s6_verify_speakers": "Verifying speaker names",
    "s7_context": "Summarizing context",
    "s8_refine": "Refining transcript",
    "s8b_translate": "Translating to English",
    "s9_assemble": "Assembling result",
    "done": "Done",
}


def stage(job, name: str, step: int, total: int, detail: str = "") -> None:
    label = LABELS.get(name, name)
    job.save(PROGRESS, {"stage": name, "label": label, "step": step, "total": total,
                        "detail": detail, "updated": time.time()})
    print(f"[{step}/{total}] {label}{f' — {detail}' if detail else ''}", flush=True)


def detail(job, text: str) -> None:
    """Update just the sub-step detail of the current stage (e.g. 'window 2/4 uploading')."""
    p = job.load(PROGRESS) if job.has(PROGRESS) else {}
    p["detail"] = text
    p["updated"] = time.time()
    job.save(PROGRESS, p)
    print(f"      … {text}", flush=True)
