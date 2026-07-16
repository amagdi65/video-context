import os
from dataclasses import dataclass

from dotenv import load_dotenv


class ConfigError(Exception):
    """Raised when a required setting is missing."""


def _require(key: str) -> str:
    value = os.getenv(key)
    if not value:
        raise ConfigError(f"{key} is required. Copy .env.example to .env and fill it in.")
    return value


def _int(key: str, default: int) -> int:
    try:
        return int(os.environ[key])
    except (KeyError, ValueError):
        return default


def _float(key: str, default: float) -> float:
    try:
        return float(os.environ[key])
    except (KeyError, ValueError):
        return default


@dataclass(frozen=True)
class Config:
    google_api_key: str
    deepgram_api_key: str
    anthropic_api_key: str
    llm_model: str                  # e.g. "google_genai:gemini-2.5-pro"
    asr_model: str                  # e.g. "deepgram:nova-3"
    asr_language: str               # Deepgram language: "multi" (code-switch), or a code like "ar", "en"
    chunk_minutes: int
    asr_chunk_minutes: int          # split audio into <this-min chunks for reliable long-file ASR
    name_confident_threshold: float
    min_vote_share: float
    max_verify_retries: int
    job_root: str

    @classmethod
    def from_env(cls) -> "Config":
        load_dotenv()
        return cls(
            google_api_key=_require("GOOGLE_API_KEY"),
            deepgram_api_key=_require("DEEPGRAM_API_KEY"),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            llm_model=os.getenv("LLM_MODEL", "google_genai:gemini-2.5-flash"),
            asr_model=os.getenv("ASR_MODEL", "deepgram:nova-3"),
            asr_language=os.getenv("ASR_LANGUAGE", "auto"),
            chunk_minutes=_int("CHUNK_MINUTES", 20),
            asr_chunk_minutes=_int("ASR_CHUNK_MINUTES", 5),
            name_confident_threshold=_float("NAME_CONFIDENT_THRESHOLD", 0.7),
            min_vote_share=_float("MIN_VOTE_SHARE", 0.6),
            max_verify_retries=_int("MAX_VERIFY_RETRIES", 2),
            job_root=os.getenv("JOB_ROOT", "./jobs"),
        )
