import time


def with_retry(fn, *, tries: int = 5, base: float = 1.5, label: str = "call"):
    """Run fn(), retrying transient failures with exponential backoff.

    Read-only API calls (ASR/LLM) are idempotent, so retrying is safe. Re-raises the
    last error after `tries` attempts so the caller can decide to degrade or fail.
    """
    last: Exception | None = None
    for attempt in range(tries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 — transient provider errors vary by SDK
            last = exc
            if attempt < tries - 1:
                wait = base ** attempt
                print(f"retry: {label} failed (attempt {attempt + 1}/{tries}): {exc}; waiting {wait:.1f}s")
                time.sleep(wait)
    raise last
