"""LLM clients: one interface, one live implementation, one cache replayer.

Every provider in this benchmark serves an OpenAI-compatible Chat Completions
endpoint, Google included, so ``OpenAICompatClient`` reaches all of them and the
registry supplies the base URL and key variable. Three provider-specific clients
(Groq, Gemini, GPT-4o) were removed once that was true of every registered
subject; the cache-key contract they used to guard is now pinned by
``tests/unit/test_openai_compat_client.py``, which asserts that the key depends
on the model and the prompt and never on the client class.
"""

from llm_leakage.clients.base import (
    DEFAULT_SYSTEM_PROMPT,
    LLMClient,
    ModelRefusal,
    SignalResponse,
)
from llm_leakage.clients.offline import CacheMiss, OfflineClient
from llm_leakage.clients.openai_compat import OpenAICompatClient

__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "CacheMiss",
    "LLMClient",
    "ModelRefusal",
    "OfflineClient",
    "OpenAICompatClient",
    "SignalResponse",
]
