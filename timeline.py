from bisect import bisect_left

from models import Anchor, VisualHit


def apply_offset(anchors: list[Anchor], t: float) -> float:
    """Map an audio time `t` to a video time using piecewise-linear interpolation of anchors.

    Anchors pair audio time (`t`) with video time (`v`); between anchors we interpolate,
    beyond the ends we hold the nearest anchor's constant offset. Empty anchors = zero offset.
    """
    if not anchors:
        return t
    pts = sorted(anchors, key=lambda a: a.t)
    if t <= pts[0].t:
        return t + (pts[0].v - pts[0].t)
    if t >= pts[-1].t:
        return t + (pts[-1].v - pts[-1].t)
    ts = [p.t for p in pts]
    i = bisect_left(ts, t)
    lo, hi = pts[i - 1], pts[i]
    frac = (t - lo.t) / (hi.t - lo.t) if hi.t != lo.t else 0.0
    return lo.v + frac * (hi.v - lo.v)


def active_name_at(visual: list[VisualHit], v: float) -> tuple[str | None, float]:
    """Return (name, confidence) of the visual hit covering video time `v`, else (None, 0.0)."""
    for hit in visual:
        if hit.start <= v <= hit.end and hit.name:
            return hit.name, hit.confidence
    return None, 0.0
