import os
import re
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor, as_completed

import progress
from artifacts import CONTEXT, SPKVERIFIED, UTTERANCES, WORDS
from llm import generate_json
from models import Assignment, Utterance, Word

_REFINE_WORKERS = 3      # concurrent refine calls; kept low so free-tier rate limits don't throttle-hang
_REFINE_TIMEOUT = 45     # seconds per refine call; a hung call gives up fast and keeps the original
_REFINE_TRIES = 2        # a refine is best-effort polish — don't burn many retries on one span

REFINE_SCHEMA = {
    "type": "object",
    "properties": {"text_refined": {"type": "string"}},
    "required": ["text_refined"],
}

SILENCE_CONF = 0.3        # below this mean confidence a span is likely hallucinated
REFINE_THRESHOLD = 0.6    # below this a span is eligible for constrained refinement
MIN_LEN_RATIO = 0.5       # refined text may not shrink below half the original
MAX_LEN_RATIO = 1.7       # ... nor grow beyond this factor (rejects wholesale rewrites)

_TOKEN = re.compile(r"[A-Za-z0-9']+")


def run(job, cfg, llm) -> None:
    if job.has(UTTERANCES):
        return
    data = job.load(WORDS)
    words = sorted((Word.from_dict(w) for w in data["words"]), key=lambda w: w.start)
    word_starts = [w.start for w in words]
    utterances = [Utterance.from_dict(u) for u in data["utterances"]]
    context = job.load(CONTEXT)
    names = _cluster_names(job.load(SPKVERIFIED))
    context_text = _context_text(context)
    system = _prompt("refine.txt")

    records = []
    to_refine = []          # indices of low-confidence spans eligible for a constrained LLM edit
    for i, utt in enumerate(utterances):
        covering = _words_in(words, word_starts, utt.start, utt.end)
        asr_conf = sum(w.confidence for w in covering) / len(covering) if covering else 0.0
        languages = sorted({w.language for w in covering})

        record = {
            "speaker": utt.speaker,
            "name": names.get(utt.speaker),
            "start": utt.start,
            "end": utt.end,
            "text_original": utt.text,
            "text_refined": utt.text,
            "refined": False,
            "asr_conf": asr_conf,
            "languages": languages,
            "needs_review": False,
            "flag": None,
        }
        if not covering or asr_conf < SILENCE_CONF:
            record["flag"], record["needs_review"] = "hallucination_in_silence", True
        elif _has_repetition(utt.text):
            record["flag"], record["needs_review"] = "repetition", True
        elif asr_conf < REFINE_THRESHOLD:
            to_refine.append(i)
        records.append(record)

    _refine_spans(job, llm, system, context, context_text, utterances, records, to_refine)
    job.save(UTTERANCES, {"utterances": records})


def _refine_spans(job, llm, system, context: dict, context_text: str,
                  utterances: list[Utterance], records: list[dict], to_refine: list[int]) -> None:
    """Refine every low-confidence span with a constrained LLM edit, concurrently — the calls are
    independent and network-bound, so a small thread pool turns a long sequential wait into a short
    one. Each edit is validated before acceptance; a failed/rejected edit keeps the original text."""
    if not to_refine:
        return
    total, done = len(to_refine), 0

    def _one(i: int) -> str:
        prev_text = utterances[i - 1].text if i > 0 else ""
        next_text = utterances[i + 1].text if i + 1 < len(utterances) else ""
        user = _refine_user(context, prev_text, utterances[i].text, next_text)
        return generate_json(llm, system, user, REFINE_SCHEMA,
                             tries=_REFINE_TRIES, timeout=_REFINE_TIMEOUT)["text_refined"]

    with ThreadPoolExecutor(max_workers=_REFINE_WORKERS) as pool:
        futures = {pool.submit(_one, i): i for i in to_refine}
        for future in as_completed(futures):
            i = futures[future]
            done += 1
            progress.detail(job, f"refining low-confidence spans {done}/{total}")
            try:
                candidate = future.result()
                if _valid_refinement(records[i]["text_original"], candidate, context_text):
                    records[i]["text_refined"], records[i]["refined"] = candidate, True
            except Exception as exc:      # a dead/slow LLM must not fail the job: keep the original
                print(f"s8_refine: span {i} refine failed, keeping original: {exc}")
                records[i]["needs_review"] = True


def _words_in(words: list, word_starts: list[float], start: float, end: float) -> list:
    """Words whose start falls in [start, end], via binary search over sorted starts."""
    lo = bisect_left(word_starts, start)
    out = []
    for w in words[lo:]:
        if w.start > end:
            break
        out.append(w)
    return out


def _cluster_names(spkverified: dict) -> dict[int, str | None]:
    assignments = [Assignment.from_dict(a) for a in spkverified["assignments"]]
    return {a.cluster: a.name for a in assignments}


def _context_text(context: dict) -> str:
    return " ".join(
        [context.get("summary", "")]
        + context.get("topics", [])
        + context.get("participants", [])
        + context.get("action_items", [])
        + context.get("glossary", [])
    )


def _refine_user(context: dict, prev_text: str, span: str, next_text: str) -> str:
    return (
        f"Meeting summary: {context.get('summary', '')}\n"
        f"Glossary: {', '.join(context.get('glossary', []))}\n"
        f"Previous line: {prev_text}\n"
        f"Next line: {next_text}\n"
        f"Span to fix: {span}"
    )


def _has_repetition(text: str) -> bool:
    """True if any n-gram (up to 4 tokens) repeats three times back-to-back."""
    tokens = text.split()
    n = len(tokens)
    for size in range(1, 5):
        if size * 3 > n:
            break
        for i in range(n - size * 3 + 1):
            gram = tokens[i:i + size]
            if tokens[i + size:i + 2 * size] == gram and tokens[i + 2 * size:i + 3 * size] == gram:
                return True
    return False


def _valid_refinement(original: str, refined: str, context_text: str) -> bool:
    """Reject edits that rewrite too much or introduce a new number/entity."""
    if original and not (MIN_LEN_RATIO <= len(refined) / len(original) <= MAX_LEN_RATIO):
        return False
    allowed = {t.lower() for t in _TOKEN.findall(f"{original} {context_text}")}
    for tok in _TOKEN.findall(refined):
        introduces_number = any(c.isdigit() for c in tok)
        introduces_name = tok[:1].isupper()
        if (introduces_number or introduces_name) and tok.lower() not in allowed:
            return False
    return True


def _prompt(name: str) -> str:
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "prompts", name)
    with open(path, encoding="utf-8") as f:
        return f.read()
