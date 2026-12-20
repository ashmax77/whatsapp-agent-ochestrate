import os
import re
import time
import logging
from collections import deque
from typing import List, Dict, Any, Optional, Tuple
from pydantic import BaseModel
from app.config import settings

log = logging.getLogger("brain.llm")

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
# One attempt only. The client falls back to SUBAGENT_MODEL on failure, and the
# gateway aborts the WhatsApp turn at 90s, so a second 60s primary wait arrives too late.
LLM_TIMEOUT_SECONDS = 25.0
LLM_MAX_RETRIES = 0
# Gemini Embedding 2 returns one vector per request in this client, and the free
# tier allows 100 embed requests per minute. Stay under that ceiling and retry
# short per-minute 429s. Daily quota waits are too long for CI or a live turn.
EMBED_MAX_PER_MINUTE = 80
EMBED_MAX_RETRIES = 4
EMBED_MAX_RETRY_WAIT_SECONDS = 120.0
_RETRY_IN_RE = re.compile(r"Please retry in ([0-9]*\.?[0-9]+)s", re.IGNORECASE)


class LLMUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LLMResponse(BaseModel):
    text: str = ""
    tool_calls: List[Dict[str, Any]] = []
    usage: LLMUsage = LLMUsage()
    latency_ms: float = 0.0
    model: str = ""


class LLMClient:
    """
    Configurable LLM client wrapper designed for seamless model & provider switching.
    Supports OpenAI, Anthropic, and compatible proxies.
    """

    def __init__(self):
        self._openai_client = None
        self._client_key: Optional[Tuple[str, str]] = None
        self._embed_times: deque[float] = deque()

    def _resolve_credentials(self) -> Tuple[str, str]:
        """
        Prefer an OpenAI-compatible key when one is set. Otherwise use GEMINI_KEY
        against Gemini's OpenAI-compatible endpoint, which is what brain/.env configures.
        """
        settings.refresh_from_env()
        openai_key = settings.OPENAI_API_KEY or settings.CODECRAFT_KEY or ""
        if openai_key:
            return openai_key, settings.OPENAI_BASE_URL or ""
        if settings.GEMINI_KEY:
            explicit_base = (os.getenv("OPENAI_BASE_URL") or "").strip()
            return settings.GEMINI_KEY, explicit_base or GEMINI_OPENAI_BASE_URL
        return "", ""

    def _get_openai_client(self):
        api_key, base_url = self._resolve_credentials()
        key_pair = (api_key, base_url)
        if self._openai_client is None or key_pair != self._client_key:
            import openai
            self._openai_client = openai.OpenAI(
                api_key=api_key or "sk-dummy",
                base_url=base_url or None,
                max_retries=LLM_MAX_RETRIES,
                timeout=LLM_TIMEOUT_SECONDS,
            )
            self._client_key = key_pair
        return self._openai_client

    def _execute_completion(
        self,
        chosen_model: str,
        formatted_messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
        tools: Optional[List[Dict[str, Any]]],
        retries: int,
        tool_choice: str,
    ) -> LLMResponse:
        start_time = time.perf_counter()
        last_error = None
        for attempt in range(retries + 1):
            try:
                client = self._get_openai_client()
                kwargs: Dict[str, Any] = {
                    "model": chosen_model,
                    "messages": formatted_messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
                if tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = tool_choice if tool_choice in ("auto", "required", "none") else "auto"

                resp = client.chat.completions.create(**kwargs)
                latency = (time.perf_counter() - start_time) * 1000

                choice = resp.choices[0]
                text_content = choice.message.content or ""
                extracted_tool_calls = []

                if choice.message.tool_calls:
                    for tc in choice.message.tool_calls:
                        extracted_tool_calls.append({
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments
                            }
                        })

                usage = LLMUsage()
                if resp.usage:
                    usage = LLMUsage(
                        prompt_tokens=resp.usage.prompt_tokens,
                        completion_tokens=resp.usage.completion_tokens,
                        total_tokens=resp.usage.total_tokens
                    )

                log.info(
                    "LLM complete model=%s latency_ms=%.1f tokens=%d",
                    chosen_model,
                    latency,
                    usage.total_tokens
                )

                return LLMResponse(
                    text=text_content,
                    tool_calls=extracted_tool_calls,
                    usage=usage,
                    latency_ms=round(latency, 2),
                    model=chosen_model
                )
            except Exception as e:
                last_error = e
                log.warning("LLM complete attempt %d failed: %s", attempt + 1, e)
                if attempt < retries:
                    time.sleep(1.0 * (attempt + 1))

        log.error("LLM complete failed after %d attempts: %s", retries + 1, last_error)
        raise RuntimeError(f"LLM call failed: {last_error}") from last_error

    def complete(
        self,
        system: str,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        max_tokens: int = 800,
        temperature: float = 0.2,
        tools: Optional[List[Dict[str, Any]]] = None,
        retries: int = 0,
        tool_choice: str = "auto",
    ) -> LLMResponse:
        """
        Executes a completion with automated retries, latency timing, and token accounting.
        Automatically falls back to settings.SUBAGENT_MODEL if the primary model fails.
        """
        settings.refresh_from_env()
        chosen_model = model or settings.SUBAGENT_MODEL

        api_key, _base_url = self._resolve_credentials()
        if not api_key:
            raise RuntimeError("No LLM API key configured in environment.")

        formatted_messages = []
        if system:
            formatted_messages.append({"role": "system", "content": system})
        formatted_messages.extend(messages)

        try:
            return self._execute_completion(
                chosen_model=chosen_model,
                formatted_messages=formatted_messages,
                max_tokens=max_tokens,
                temperature=temperature,
                tools=tools,
                retries=retries,
                tool_choice=tool_choice,
            )
        except Exception as primary_err:
            fallback_model = settings.SUBAGENT_MODEL
            err_lower = str(primary_err).lower()
            if (
                fallback_model
                and chosen_model != fallback_model
                and "connection error" not in err_lower
            ):
                log.warning(
                    "Primary model %s failed (%s); falling back to %s.",
                    chosen_model,
                    primary_err,
                    fallback_model,
                )
                return self._execute_completion(
                    chosen_model=fallback_model,
                    formatted_messages=formatted_messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    tools=tools,
                    retries=retries,
                    tool_choice=tool_choice,
                )
            raise

    def _wait_for_embed_slot(self) -> None:
        now = time.monotonic()
        while self._embed_times and now - self._embed_times[0] >= 60.0:
            self._embed_times.popleft()
        if len(self._embed_times) < EMBED_MAX_PER_MINUTE:
            return
        sleep_for = 60.0 - (now - self._embed_times[0]) + 0.05
        if sleep_for > 0:
            log.warning("Embedding rate limit window is full; sleeping %.1fs", sleep_for)
            time.sleep(sleep_for)
        now = time.monotonic()
        while self._embed_times and now - self._embed_times[0] >= 60.0:
            self._embed_times.popleft()

    def _embed_retry_wait(self, exc: Exception) -> Optional[float]:
        message = str(exc)
        if "429" not in message and "RESOURCE_EXHAUSTED" not in message:
            return None
        if "per day" in message.lower():
            return None
        match = _RETRY_IN_RE.search(message)
        wait = float(match.group(1)) if match else 60.0
        if wait > EMBED_MAX_RETRY_WAIT_SECONDS:
            return None
        return max(wait, 0.0)

    def embed(self, text: str, model: Optional[str] = None) -> List[float]:
        """
        Generates text embedding vector.
        """
        chosen_model = model or settings.EMBEDDING_MODEL
        client = self._get_openai_client()
        last_error: Optional[Exception] = None
        for attempt in range(EMBED_MAX_RETRIES + 1):
            self._wait_for_embed_slot()
            try:
                resp = client.embeddings.create(input=[text], model=chosen_model)
                self._embed_times.append(time.monotonic())
                return resp.data[0].embedding
            except Exception as exc:
                self._embed_times.append(time.monotonic())
                last_error = exc
                wait = self._embed_retry_wait(exc)
                if wait is None or attempt >= EMBED_MAX_RETRIES:
                    raise
                log.warning(
                    "Embedding request hit a short quota limit (%s). Retrying in %.1fs.",
                    exc,
                    wait,
                )
                time.sleep(wait)
        raise last_error or RuntimeError("Embedding request failed")


llm_client = LLMClient()
