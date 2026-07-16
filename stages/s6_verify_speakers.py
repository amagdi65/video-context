from difflib import SequenceMatcher

from artifacts import SOURCE, SPKMAP, SPKVERIFIED, TNAMES
from models import Assignment


def run(job, cfg, llm) -> None:
    if job.has(SPKVERIFIED):
        return
    assignments = [Assignment.from_dict(a) for a in job.load(SPKMAP)["assignments"]]
    closed_set = _closed_set(job.load(SOURCE)["roster"], job.load(TNAMES)["registry"])

    _gate(assignments, cfg.name_confident_threshold)
    _eliminate(assignments, closed_set, cfg.max_verify_retries)
    job.save(SPKVERIFIED, {"assignments": assignments})


def _gate(assignments: list[Assignment], threshold: float) -> None:
    """Phase A: confirm every cluster whose winning name clears the confidence threshold.
    Chunked long-file diarization means one person legitimately appears as several clusters
    (one per chunk), so a shared name is NOT a conflict — identity is unified by name in s9.
    This also self-heals over-clustering (a split voice) since the pieces merge under one name."""
    for a in assignments:
        if a.name is not None and a.confidence >= threshold:
            a.needs_review, a.resolved_by = False, "vote"
        else:
            a.needs_review, a.resolved_by = True, "unresolved"


def _eliminate(assignments: list[Assignment], closed_set: list[str], max_retries: int) -> None:
    """Phase B: hand leftover names to leftover clusters where the choice is unambiguous."""
    for _ in range(max_retries):
        if not _resolve_round(assignments, closed_set):
            break


def _resolve_round(assignments: list[Assignment], closed_set: list[str]) -> bool:
    unused = _unused_names(assignments, closed_set)
    unassigned = [a for a in assignments if a.needs_review]
    if not unassigned or not unused:
        return False
    if len(unassigned) == 1 and len(unused) == 1:
        _assign(unassigned[0], unused[0])
        return True
    changed = False
    for a in unassigned:
        feasible = _feasible_names(a, unused)
        if len(feasible) == 1:
            _assign(a, feasible[0])
            unused.remove(feasible[0])
            changed = True
    return changed


def _feasible_names(assignment: Assignment, unused: list[str]) -> list[str]:
    if assignment.votes:
        return [n for n in unused if any(_fuzzy_match(n, voted) for voted in assignment.votes)]
    return list(unused) if len(unused) == 1 else []


def _unused_names(assignments: list[Assignment], closed_set: list[str]) -> list[str]:
    taken = [a.name for a in assignments if not a.needs_review and a.name]
    return [n for n in closed_set if not any(_fuzzy_match(n, t) for t in taken)]


def _closed_set(roster: list[str], registry: list[str]) -> list[str]:
    names = list(roster)
    for n in registry:
        if not any(_fuzzy_match(n, m) for m in names):
            names.append(n)
    return names


def _assign(assignment: Assignment, name: str) -> None:
    assignment.name = name
    assignment.needs_review = False
    assignment.resolved_by = "elimination"


def _fuzzy_match(a: str, b: str) -> bool:
    ta, tb = set(a.lower().split()), set(b.lower().split())
    if ta and tb and (ta <= tb or tb <= ta):   # first-name ("Omar") ↔ full-name ("Omar Farouk")
        return True
    return SequenceMatcher(None, a.lower(), b.lower()).ratio() >= 0.8
