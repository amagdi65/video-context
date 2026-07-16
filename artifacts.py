import json
import os
from dataclasses import asdict, is_dataclass
from typing import Any

# Artifact filenames — the on-disk contract between stages (one source of truth).
SOURCE = "source.json"                  # {"video": path, "roster": [...]} — seeded by pipeline
MANIFEST = "manifest.json"
AUDIO = "audio.flac"                    # lossless + ~half of raw WAV → reliable ASR on long files
WORDS = "words.json"                    # {"words": [...], "utterances": [...]}
VISUAL = "visual_timeline.json"         # {"visual": [...], "names": [...]}
TNAMES = "transcript_names.json"        # {"transcript_names": [...], "registry": [...]}
OFFSET = "offset.json"                  # {"anchors": [...], "agreement": float}
SPKMAP = "speaker_map.json"             # {"assignments": [...]}
SPKVERIFIED = "speaker_map.verified.json"
CONTEXT = "context.json"
UTTERANCES = "utterances.refined.json"
TRANSLATED = "utterances.translated.json"   # utterances + an English translation of each
RESULT = "result.json"
PROGRESS = "progress.json"              # live {stage, step, total, detail} for tracking a running job


def _to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, list):
        return [_to_jsonable(item) for item in obj]
    if isinstance(obj, dict):
        return {key: _to_jsonable(value) for key, value in obj.items()}
    return obj


class JobDir:
    """The job folder is the pipeline state: presence of an artifact = that stage is done."""

    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def path(self, name: str) -> str:
        return os.path.join(self.root, name)

    def has(self, name: str) -> bool:
        return os.path.exists(self.path(name))

    def load(self, name: str) -> Any:
        with open(self.path(name), encoding="utf-8") as f:
            return json.load(f)

    def save(self, name: str, data: Any) -> None:
        with open(self.path(name), "w", encoding="utf-8") as f:
            json.dump(_to_jsonable(data), f, ensure_ascii=False, indent=2)
