import os
from difflib import SequenceMatcher

from artifacts import SOURCE, TNAMES, VISUAL, WORDS
from llm import generate_json
from models import TranscriptName, Utterance

_PROMPT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "prompts", "transcript_names.txt")

_SCHEMA = {
    "type": "object",
    "properties": {
        "names": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "kind": {"type": "string", "enum": ["self_intro", "vocative", "mention"]},
                    "utterance": {"type": "integer"},
                    "speaker": {"type": "integer"},
                },
                "required": ["name", "kind", "utterance", "speaker"],
            },
        }
    },
    "required": ["names"],
}


def _similar(a: str, b: str) -> bool:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio() >= 0.85


def _add(registry: list[str], name: str) -> None:
    """Append a name unless a fuzzy-equivalent one is already present."""
    if name and not any(_similar(name, r) for r in registry):
        registry.append(name)


def run(job, cfg, llm) -> None:
    if job.has(TNAMES):
        return

    utterances = [Utterance.from_dict(u) for u in job.load(WORDS)["utterances"]]
    transcript = "\n".join(f"[{i}] (speaker {u.speaker}): {u.text}" for i, u in enumerate(utterances))

    system = open(_PROMPT_PATH, encoding="utf-8").read()
    result = generate_json(llm, system, transcript, _SCHEMA)
    transcript_names = [TranscriptName.from_dict(n) for n in result.get("names", [])]

    roster = job.load(SOURCE).get("roster", [])
    visual_names = job.load(VISUAL)["names"] if job.has(VISUAL) else []

    # Seed = roster ∪ visual (fuzzy-deduped); these are the corroborating anchors.
    registry: list[str] = []
    for name in roster + visual_names:
        _add(registry, name)
    seed = list(registry)

    vocatives = [n.name for n in transcript_names if n.kind == "vocative"]
    for tn in transcript_names:
        corroborated = (
            tn.kind == "self_intro"
            or (tn.kind == "vocative"
                and (sum(1 for v in vocatives if _similar(v, tn.name)) >= 2
                     or any(_similar(tn.name, s) for s in seed)))
        )
        if corroborated:
            _add(registry, tn.name)

    job.save(TNAMES, {"transcript_names": transcript_names, "registry": registry})
