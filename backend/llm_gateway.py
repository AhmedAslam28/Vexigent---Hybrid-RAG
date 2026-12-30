"""
llm_gateway.py — The single entry point for every LLM call in Vexigent.

Built on LiteLLM, so one model string ("openrouter/openai/gpt-4o-mini",
"openai/gpt-4o-mini", "anthropic/claude-...", "ollama/llama3", ...) and the
one matching key select the provider. Nothing else in the codebase imports a
provider SDK.

Exports
-------
LLMError          Raised on any provider failure (never returned as answer text).
resolve_model()   Validate a client-requested model against LLM_MODEL_CHOICES.
complete()        Chat completion → str.
complete_json()   Chat completion parsed as a JSON object → dict.
describe_image()  Vision completion for one image file → str.
get_chat_model()  LangChain ChatModel (ChatLiteLLM) for the ReAct agent.
is_configured()   Whether the environment holds a key for LLM_MODEL.
"""

import base64
import json
import logging
import mimetypes
import re
from typing import Any, Dict, List, Optional, Union

import litellm

from config import (
    LLM_API_BASE, LLM_API_KEY, LLM_MAX_TOKENS, LLM_MODEL,
    LLM_MODEL_CHOICES, LLM_REASONING_EFFORT, LLM_TIMEOUT, VISION_MODEL,
)

logger = logging.getLogger(__name__)

litellm.suppress_debug_info = True
litellm.drop_params = True   # silently drop params a provider does not support

Messages = Union[str, List[Dict[str, Any]]]

# Model families that reject temperature/max_tokens and take reasoning effort instead.
_REASONING_PREFIXES = ("gpt-5", "gpt-6", "o1", "o3", "o4")


class LLMError(RuntimeError):
    """Any failure talking to the LLM provider."""


def resolve_model(requested: Optional[str]) -> str:
    """Return the requested model if it is on the allow-list, else the default."""
    if requested and requested in LLM_MODEL_CHOICES:
        return requested
    if requested:
        logger.info("Model %r not in LLM_MODEL_CHOICES — using %s", requested, LLM_MODEL)
    return LLM_MODEL


def _call_kwargs(model: str) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {"model": model, "timeout": LLM_TIMEOUT, "num_retries": 2}
    if LLM_API_KEY:
        kwargs["api_key"] = LLM_API_KEY
    if LLM_API_BASE:
        kwargs["api_base"] = LLM_API_BASE
    return kwargs


def is_reasoning_model(model: str) -> bool:
    """'openai/gpt-6-luna' or 'openrouter/openai/o3' → True."""
    return model.rsplit("/", 1)[-1].lower().startswith(_REASONING_PREFIXES)


def _sampling_kwargs(model: str, max_tokens: int, temperature: float) -> Dict[str, Any]:
    """Token limit + sampling args in the form the model family accepts."""
    if is_reasoning_model(model):
        return {"max_completion_tokens": max_tokens, "reasoning_effort": LLM_REASONING_EFFORT}
    return {"max_tokens": max_tokens, "temperature": temperature}


def _as_messages(messages: Messages, system: Optional[str] = None) -> List[Dict[str, Any]]:
    msgs = [{"role": "user", "content": messages}] if isinstance(messages, str) else list(messages)
    if system:
        msgs.insert(0, {"role": "system", "content": system})
    return msgs


def complete(
    messages: Messages,
    model: Optional[str] = None,
    system: Optional[str] = None,
    max_tokens: int = LLM_MAX_TOKENS,
    temperature: float = 0.0,
    **extra: Any,
) -> str:
    """Run a chat completion and return the text. Raises LLMError on failure."""
    model = model or LLM_MODEL
    try:
        resp = litellm.completion(
            messages=_as_messages(messages, system),
            **_sampling_kwargs(model, max_tokens, temperature),
            **_call_kwargs(model),
            **extra,
        )
        content = resp.choices[0].message.content
    except Exception as e:
        logger.error("LLM call failed (model=%s): %s", model, e)
        raise LLMError(f"{type(e).__name__}: {e}") from e
    if not content or not content.strip():
        raise LLMError(f"Empty response from {model}")
    return content.strip()


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_object(text: str) -> Dict[str, Any]:
    """Parse the first JSON object in an LLM reply (tolerates ``` fences / prose)."""
    cleaned = _FENCE_RE.sub("", text.strip())
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise LLMError(f"Model did not return JSON: {text[:200]!r}")
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError as e:
            raise LLMError(f"Model returned invalid JSON: {e}") from e
    if not isinstance(obj, dict):
        raise LLMError("Model returned JSON that is not an object")
    return obj


def complete_json(messages: Messages, model: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
    """Chat completion that must return a JSON object."""
    text = complete(messages, model=model, response_format={"type": "json_object"}, **kwargs)
    return parse_json_object(text)


def describe_image(image_path: str, prompt: str, model: Optional[str] = None, max_tokens: int = 800) -> str:
    """Send one image + prompt to the vision model. Raises LLMError on failure."""
    mime_type, _ = mimetypes.guess_type(image_path)
    if not mime_type or not mime_type.startswith("image/"):
        mime_type = "image/jpeg"
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    messages = [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
    ]}]
    return complete(messages, model=model or VISION_MODEL, max_tokens=max_tokens)


def get_chat_model(model: Optional[str] = None, max_tokens: int = 2048):
    """LangChain ChatModel routed through LiteLLM (same model string, same key)."""
    try:
        from langchain_litellm import ChatLiteLLM
    except ImportError:  # older installs
        from langchain_community.chat_models import ChatLiteLLM

    model = model or LLM_MODEL
    kwargs: Dict[str, Any] = {
        "model": model,
        "request_timeout": LLM_TIMEOUT,
        "max_retries": 2,
    }
    if is_reasoning_model(model):
        kwargs["model_kwargs"] = {"max_completion_tokens": max_tokens,
                                  "reasoning_effort": LLM_REASONING_EFFORT}
    else:
        kwargs.update(temperature=0, max_tokens=max_tokens)
    if LLM_API_KEY:
        kwargs["api_key"] = LLM_API_KEY
    if LLM_API_BASE:
        kwargs["api_base"] = LLM_API_BASE
    return ChatLiteLLM(**kwargs)


def is_configured(model: Optional[str] = None) -> bool:
    """True if a key for the model is present (no network call)."""
    if LLM_API_KEY:
        return True
    try:
        return bool(litellm.validate_environment(model or LLM_MODEL).get("keys_in_environment"))
    except Exception:
        return False
