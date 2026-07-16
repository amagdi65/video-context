import os
import re

import progress
from artifacts import JobDir, RESULT, SOURCE
from config import Config
from llm import build_llm
from stages import (s1_ingest, s2_asr, s3_visual_names, s3b_transcript_names, s4_align, s5_fuse,
                    s6_verify_speakers, s7_context, s8_refine, s8b_translate, s9_assemble)

STAGES = [s1_ingest, s2_asr, s3_visual_names, s3b_transcript_names, s4_align, s5_fuse,
          s6_verify_speakers, s7_context, s8_refine, s8b_translate, s9_assemble]


def _job_dir_for(video_path: str, cfg: Config) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(video_path))[0])
    return os.path.join(cfg.job_root, slug)


def run(video_path: str, cfg: Config, roster: list[str] | None = None) -> str:
    job = JobDir(_job_dir_for(video_path, cfg))
    if not job.has(SOURCE):
        job.save(SOURCE, {"video": os.path.abspath(video_path), "roster": roster or []})
    llm = build_llm(cfg)                 # LLM/vision steps; asr.py talks to Deepgram directly
    total = len(STAGES)
    for i, stage in enumerate(STAGES, 1):
        progress.stage(job, stage.__name__.rsplit(".", 1)[-1], i, total)
        stage.run(job, cfg, llm)         # each self-skips if its output artifact exists
    progress.stage(job, "done", total, total)
    return job.path(RESULT)
