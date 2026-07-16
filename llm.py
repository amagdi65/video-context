from concurrent.futures import ThreadPoolExecutor

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from config import Config
from retry import with_retry

_LLM_TIMEOUT = 120       # seconds; an LLM call that hangs at the socket must not stall the job


def _guard(fn, timeout: int):
    """Run a blocking LLM call with a hard wall-clock cap. The SDK can hang without raising
    (server never responds), which with_retry alone can't recover from; a timeout turns the hang
    into a TimeoutError that with_retry re-attempts."""
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        return executor.submit(fn).result(timeout=timeout)
    finally:
        executor.shutdown(wait=False)


def build_llm(cfg: Config) -> BaseChatModel:
    # Provider is chosen entirely by the model string, e.g. "google_genai:gemini-2.5-pro".
    return init_chat_model(cfg.llm_model, temperature=0)


def generate_json(llm: BaseChatModel, system: str, user: str, schema: dict,
                  tries: int = 5, timeout: int = _LLM_TIMEOUT) -> dict:
    messages = [SystemMessage(system), HumanMessage(user)]
    structured = llm.with_structured_output(schema)
    # tries/timeout are tunable per call: the bulk transcript-refine (s8) fires many calls and uses
    # a short timeout + few retries so a rate-limit-induced hang degrades to the original text fast,
    # rather than blocking the job on a slow response.
    return with_retry(lambda: _guard(lambda: structured.invoke(messages), timeout),
                      label="llm.generate_json", tries=tries)
