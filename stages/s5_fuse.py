from difflib import SequenceMatcher

from artifacts import OFFSET, SPKMAP, TNAMES, VISUAL, WORDS
from models import Anchor, Assignment, TranscriptName, Utterance, VisualHit
from timeline import active_name_at, apply_offset

_VISUAL_WEIGHT = 1.0        # per sampled second the active tile shows a name
_SELF_INTRO_WEIGHT = 5.0    # the cluster said "I'm X" — strong direct link
_VOCATIVE_WEIGHT = 0.5      # someone addressed X just before this cluster spoke


def _match(name: str, registry: list[str]) -> str | None:
    """Map a raw name to its canonical registry entry (exact, else best fuzzy ≥0.85)."""
    if not name:
        return None
    best, best_ratio = None, 0.85
    for r in registry:
        if r.lower() == name.lower():
            return r
        ratio = SequenceMatcher(None, r.lower(), name.lower()).ratio()
        if ratio >= best_ratio:
            best, best_ratio = r, ratio
    return best


def _vote(votes: dict[str, dict[str, float]], name: str, signal: str, weight: float) -> None:
    tally = votes.setdefault(name, {})
    tally[signal] = tally.get(signal, 0.0) + weight


def run(job, cfg, llm) -> None:
    if job.has(SPKMAP):
        return

    utterances = [Utterance.from_dict(u) for u in job.load(WORDS)["utterances"]]
    visual = [VisualHit.from_dict(h) for h in job.load(VISUAL)["visual"]]
    tnames = job.load(TNAMES)
    registry = tnames["registry"]
    transcript_names = [TranscriptName.from_dict(n) for n in tnames["transcript_names"]]
    anchors = [Anchor.from_dict(a) for a in job.load(OFFSET)["anchors"]]

    assignments: list[Assignment] = []
    for cluster in sorted({u.speaker for u in utterances}):
        votes: dict[str, dict[str, float]] = {}

        # Visual: sample each second of the cluster's utterances, map audio→video, read tile.
        for u in (x for x in utterances if x.speaker == cluster):
            t = u.start
            while t <= u.end:
                name, _ = active_name_at(visual, apply_offset(anchors, t))
                matched = _match(name, registry)
                if matched:
                    _vote(votes, matched, "visual", _VISUAL_WEIGHT)
                t += 1.0

        # Self-intro: this cluster introduced itself.
        for tn in transcript_names:
            if tn.kind == "self_intro" and tn.speaker == cluster:
                matched = _match(tn.name, registry)
                if matched:
                    _vote(votes, matched, "self_intro", _SELF_INTRO_WEIGHT)

        # Vocative: a name addressed in the utterance right before this cluster's first turn.
        first_idx = next((i for i, u in enumerate(utterances) if u.speaker == cluster), None)
        if first_idx is not None and first_idx > 0:
            for tn in transcript_names:
                if tn.kind == "vocative" and tn.utterance == first_idx - 1:
                    matched = _match(tn.name, registry)
                    if matched:
                        _vote(votes, matched, "vocative", _VOCATIVE_WEIGHT)

        totals = {name: sum(tally.values()) for name, tally in votes.items()}
        total_weight = sum(totals.values())
        winner = max(totals, key=totals.get) if total_weight > 0 else None
        share = totals[winner] / total_weight if winner else 0.0
        confident = share >= cfg.min_vote_share

        assignments.append(Assignment(
            cluster=cluster,
            name=winner,
            confidence=share,
            needs_review=not confident,
            resolved_by="vote" if confident else "weak",
            votes=votes,
        ))

    job.save(SPKMAP, {"assignments": assignments})
