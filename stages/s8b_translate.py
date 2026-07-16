from concurrent.futures import ThreadPoolExecutor, as_completed

import progress
from artifacts import TRANSLATED, UTTERANCES
from llm import generate_json

_BATCH = 25              # utterances per translation call — batching keeps it cheap and fast
_WORKERS = 4             # concurrent batches; low enough not to trip free-tier rate limits

_SCHEMA = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"i": {"type": "integer"}, "en": {"type": "string"}},
                "required": ["i", "en"],
            },
        }
    },
    "required": ["lines"],
}

_SYSTEM = (
    "Translate each numbered line of meeting transcript to natural English. Keep the exact meaning; "
    "do not add, drop, or invent information. If a line is already English, return it unchanged. "
    "Return every line by its original index number. JSON only."
)


def run(job, cfg, llm) -> None:
    if job.has(TRANSLATED):
        return
    records = job.load(UTTERANCES)["utterances"]
    texts = [(r.get("text_refined") or r.get("text_original") or "") for r in records]
    batches = [list(range(k, min(k + _BATCH, len(texts)))) for k in range(0, len(texts), _BATCH)]

    english = _translate_batches(job, llm, texts, batches)
    for i, record in enumerate(records):
        record["text_english"] = english.get(i, texts[i])   # fall back to the original on any miss
    job.save(TRANSLATED, {"utterances": records})


def _translate_batches(job, llm, texts: list[str], batches: list[list[int]]) -> dict[int, str]:
    """Translate every utterance to English concurrently; a failed batch keeps the originals so the
    job never breaks on a slow/rate-limited call."""
    english: dict[int, str] = {}
    total, done = len(batches), 0

    def _one(indices: list[int]) -> dict[int, str]:
        payload = "\n".join(f"[{i}] {texts[i]}" for i in indices)
        result = generate_json(llm, _SYSTEM, payload, _SCHEMA, tries=2, timeout=60)
        return {line["i"]: line["en"] for line in result.get("lines", [])}

    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        futures = {pool.submit(_one, b): b for b in batches}
        for future in as_completed(futures):
            done += 1
            progress.detail(job, f"translating batch {done}/{total}")
            try:
                english.update(future.result())
            except Exception as exc:      # keep originals for this batch rather than fail the job
                print(f"s8b_translate: a batch failed, keeping original text: {exc}")
    return english
