from difflib import SequenceMatcher
from statistics import median

from artifacts import OFFSET, TNAMES, VISUAL, WORDS
from models import Anchor, TranscriptName, Utterance, VisualHit

MAX_LAG = 10.0          # seconds; widest audio↔visual gap a turn match may span
DELTA_THRESHOLD = 3.0   # seconds; anchors farther than this from the median offset are outliers


def run(job, cfg, llm) -> None:
    if job.has(OFFSET):
        return
    utterances = [Utterance.from_dict(u) for u in job.load(WORDS)["utterances"]]
    visual = [VisualHit.from_dict(v) for v in job.load(VISUAL)["visual"]]
    names = [TranscriptName.from_dict(n) for n in job.load(TNAMES)["transcript_names"]]

    anchors = _self_intro_anchors(names, utterances, visual)
    anchors += _turn_match_anchors(utterances, visual)
    kept, agreement = _reject_outliers(anchors)
    job.save(OFFSET, {"anchors": kept, "agreement": agreement})


def _self_intro_anchors(names: list[TranscriptName], utterances: list[Utterance],
                        visual: list[VisualHit]) -> list[Anchor]:
    anchors = []
    for n in names:
        if n.kind != "self_intro" or not 0 <= n.utterance < len(utterances):
            continue
        t = utterances[n.utterance].start
        v = _nearest_visual_start(visual, n.name, t)
        if v is not None:
            anchors.append(Anchor(t, v, "self_intro"))
    return anchors


def _nearest_visual_start(visual: list[VisualHit], name: str, t: float) -> float | None:
    """Start of the matching visual hit closest in time to `t` (the self-intro utterance)."""
    starts = [hit.start for hit in visual if hit.name and _fuzzy_match(hit.name, name)]
    return min(starts, key=lambda s: abs(s - t)) if starts else None


def _turn_match_anchors(utterances: list[Utterance], visual: list[VisualHit]) -> list[Anchor]:
    audio_times = _change_times(utterances, lambda u: u.speaker)
    visual_times = _change_times(visual, lambda h: h.name)
    anchors = []
    j = 0
    for t in audio_times:
        while j < len(visual_times) and visual_times[j] < t - MAX_LAG:
            j += 1
        if j < len(visual_times) and abs(visual_times[j] - t) <= MAX_LAG:
            anchors.append(Anchor(t, visual_times[j], "turn_match"))
            j += 1
    return anchors


def _change_times(spans, key) -> list[float]:
    """Start times of spans where `key` differs from the previous span (turn changes)."""
    times = []
    previous = object()
    for span in spans:
        value = key(span)
        if value != previous:
            times.append(span.start)
            previous = value
    return times


def _reject_outliers(anchors: list[Anchor]) -> tuple[list[Anchor], float]:
    if not anchors:
        return [], 0.0
    center = median(a.v - a.t for a in anchors)
    kept = [a for a in anchors if abs((a.v - a.t) - center) <= DELTA_THRESHOLD]
    return kept, len(kept) / len(anchors)


def _fuzzy_match(a: str, b: str) -> bool:
    ta, tb = set(a.lower().split()), set(b.lower().split())
    if ta and tb and (ta <= tb or tb <= ta):   # first-name ("Omar") ↔ full-name ("Omar Farouk")
        return True
    return SequenceMatcher(None, a.lower(), b.lower()).ratio() >= 0.8
