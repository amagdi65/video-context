import os

from artifacts import CONTEXT, SPKVERIFIED, WORDS
from llm import generate_json
from models import Assignment, Utterance

CONTEXT_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "topics": {"type": "array", "items": {"type": "string"}},
        "participants": {"type": "array", "items": {"type": "string"}},
        "action_items": {"type": "array", "items": {"type": "string"}},
        "glossary": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "topics", "participants", "action_items", "glossary"],
}


def run(job, cfg, llm) -> None:
    if job.has(CONTEXT):
        return
    utterances = [Utterance.from_dict(u) for u in job.load(WORDS)["utterances"]]
    names = _cluster_names(job.load(SPKVERIFIED))
    transcript = "\n".join(
        f"{names.get(u.speaker) or f'Speaker {u.speaker}'}: {u.text}" for u in utterances
    )
    context = generate_json(llm, _prompt("context.txt"), transcript, CONTEXT_SCHEMA)
    job.save(CONTEXT, context)


def _cluster_names(spkverified: dict) -> dict[int, str | None]:
    assignments = [Assignment.from_dict(a) for a in spkverified["assignments"]]
    return {a.cluster: a.name for a in assignments}


def _prompt(name: str) -> str:
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "prompts", name)
    with open(path, encoding="utf-8") as f:
        return f.read()
