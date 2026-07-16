from dataclasses import dataclass, field


@dataclass
class Word:
    text: str
    start: float
    end: float
    confidence: float
    speaker: int
    language: str

    @classmethod
    def from_dict(cls, d: dict) -> "Word":
        return cls(d["text"], d["start"], d["end"], d["confidence"], d["speaker"], d["language"])


@dataclass
class Utterance:
    start: float
    end: float
    speaker: int
    text: str
    languages: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "Utterance":
        return cls(d["start"], d["end"], d["speaker"], d["text"], d.get("languages", []))


@dataclass
class VisualHit:
    """A span in which `name` is the active speaker on screen (video timeline)."""
    start: float
    end: float
    name: str | None
    confidence: float

    @classmethod
    def from_dict(cls, d: dict) -> "VisualHit":
        return cls(d["start"], d["end"], d.get("name"), d["confidence"])


@dataclass
class TranscriptName:
    name: str
    kind: str            # "self_intro" | "vocative" | "mention"
    utterance: int       # index into the utterance list
    speaker: int         # cluster that uttered it

    @classmethod
    def from_dict(cls, d: dict) -> "TranscriptName":
        return cls(d["name"], d["kind"], d["utterance"], d["speaker"])


@dataclass
class Anchor:
    """A matched (audio_time, video_time) pair used to fit the drift-tolerant offset."""
    t: float             # audio timeline
    v: float             # video timeline
    src: str             # "self_intro" | "turn_match"

    @classmethod
    def from_dict(cls, d: dict) -> "Anchor":
        return cls(d["t"], d["v"], d["src"])


@dataclass
class Assignment:
    cluster: int
    name: str | None
    confidence: float
    needs_review: bool
    resolved_by: str                       # "vote" | "elimination" | "unresolved"
    votes: dict[str, dict[str, float]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "Assignment":
        return cls(d["cluster"], d.get("name"), d["confidence"],
                   d["needs_review"], d["resolved_by"], d.get("votes", {}))
