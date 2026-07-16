from artifacts import CONTEXT, OFFSET, RESULT, SOURCE, SPKVERIFIED, TRANSLATED
from models import Assignment


def run(job, cfg, llm) -> None:
    if job.has(RESULT):
        return
    context = job.load(CONTEXT)
    assignments = [Assignment.from_dict(a) for a in job.load(SPKVERIFIED)["assignments"]]
    utterances = job.load(TRANSLATED)["utterances"]
    offset = job.load(OFFSET)
    source = job.load(SOURCE)

    speakers = _merge_by_name(assignments)

    mapped = [
        {
            "speaker_cluster": u["speaker"],
            "name": u["name"],
            "start": u["start"],
            "end": u["end"],
            "text_original": u["text_refined"] or u["text_original"],
            "text_english": u.get("text_english") or u["text_refined"] or u["text_original"],
            "refined": u["refined"],
            "asr_confidence": u["asr_conf"],
            "languages": u["languages"],
            "needs_review": u["needs_review"],
            "flag": u["flag"],
        }
        for u in utterances
    ]

    result = {
        "context": context,
        "speakers": speakers,
        "utterances": mapped,
        "meta": {
            "offset_agreement": offset["agreement"],
            "asr_model": cfg.asr_model,
            "llm_model": cfg.llm_model,
            "name_source": "roster+visual+transcript" if source["roster"] else "visual+transcript",
        },
    }
    job.save(RESULT, result)


def _merge_by_name(assignments: list[Assignment]) -> list[dict]:
    """One participant per real name. Long-file ASR is chunked, so a person spans several
    diarization clusters (one per chunk); they share a name and are merged into a single
    speaker entry. Unnamed clusters stay separate (each still needs review)."""
    by_name: dict[str, list[Assignment]] = {}
    speakers: list[dict] = []
    for a in assignments:
        if a.name is None:
            speakers.append(_speaker([a]))
        else:
            by_name.setdefault(a.name, []).append(a)
    speakers.extend(_speaker(members) for members in by_name.values())
    return speakers


def _speaker(members: list[Assignment]) -> dict:
    clusters = sorted(m.cluster for m in members)
    votes: dict[str, dict] = {}
    for m in members:
        for name, tally in m.votes.items():
            merged = votes.setdefault(name, {})
            for signal, weight in tally.items():
                merged[signal] = merged.get(signal, 0.0) + weight
    return {
        "cluster_ids": clusters,
        "name": members[0].name,
        "confidence": max(m.confidence for m in members),
        "evidence": {"votes": votes, "resolved_by": members[0].resolved_by},
        "needs_review": all(m.needs_review for m in members),
    }
