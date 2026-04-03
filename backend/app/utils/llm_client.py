"""
LLM Client Wrapper
Supports Anthropic (Claude) and OpenAI-compatible APIs (Ollama, etc.)

Backend selection:
  - Anthropic (default): ANTHROPIC_API_KEY set, or LLM_API_KEY starts with "sk-ant-",
    or LLM_BASE_URL contains "anthropic.com", or LLM_BASE_URL is unset.
  - OpenAI-compatible (Ollama, etc.): LLM_BASE_URL is set to a non-Anthropic endpoint.
"""

import json
import logging
import os
import re
import time
from typing import Optional, Dict, Any, List
from openai import OpenAI

from ..config import Config

logger = logging.getLogger('mirofish.llm_client')


class LLMClient:
    """Unified LLM Client — routes to Anthropic or OpenAI-compatible backend."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 300.0
    ):
        self.api_key = api_key or Config.LLM_API_KEY
        self.base_url = base_url if base_url is not None else Config.LLM_BASE_URL
        self.model = model or Config.LLM_MODEL_NAME

        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY (or LLM_API_KEY) not configured")

        if self._is_anthropic():
            import anthropic as _anthropic
            self._ant_client = _anthropic.Anthropic(api_key=self.api_key, timeout=timeout)
            self.client = None
        else:
            self._ant_client = None
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=timeout,
            )

        # Ollama context window size — prevents prompt truncation.
        self._num_ctx = int(os.environ.get('OLLAMA_NUM_CTX', '8192'))

    def _is_anthropic(self) -> bool:
        """True when the configured backend is Anthropic Claude."""
        key = self.api_key or ''
        url = self.base_url or ''
        return key.startswith('sk-ant-') or 'anthropic.com' in url or not url

    def _is_ollama(self) -> bool:
        """True when the configured backend is a local Ollama server."""
        return '11434' in (self.base_url or '')

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        response_format: Optional[Dict] = None
    ) -> str:
        """
        Send a chat request and return the response text.

        Args:
            messages: Message list (role/content dicts, system messages supported)
            temperature: Sampling temperature
            max_tokens: Maximum output tokens
            response_format: Response format hint (ignored for Anthropic)

        Returns:
            Model response text
        """
        if self._is_anthropic():
            return self._chat_anthropic(messages, temperature, max_tokens)
        return self._chat_openai(messages, temperature, max_tokens, response_format)

    def chat_json(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 4096
    ) -> Dict[str, Any]:
        """
        Send a chat request and return parsed JSON.

        For Anthropic: relies on prompt-based JSON output (no native JSON mode).
        For OpenAI-compatible: uses response_format={"type": "json_object"}.

        Returns:
            Parsed JSON object
        """
        if self._is_anthropic():
            response = self.chat(messages=messages, temperature=temperature, max_tokens=max_tokens)
        else:
            response = self.chat(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"}
            )

        # Clean markdown code block markers
        cleaned = response.strip()
        cleaned = re.sub(r'^```(?:json)?\s*\n?', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\n?```\s*$', '', cleaned)
        cleaned = cleaned.strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            # Claude sometimes appends explanatory text after valid JSON.
            # raw_decode() parses just the first JSON value and ignores trailing text.
            try:
                result, _ = json.JSONDecoder().raw_decode(cleaned)
                return result
            except json.JSONDecodeError:
                raise ValueError(f"Invalid JSON format from LLM: {cleaned}")

    # ------------------------------------------------------------------
    # Backend implementations
    # ------------------------------------------------------------------

    def _chat_anthropic(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int
    ) -> str:
        """Call the Anthropic Messages API."""
        system_parts: List[str] = []
        user_messages: List[Dict[str, str]] = []

        for msg in messages:
            if msg['role'] == 'system':
                system_parts.append(msg['content'])
            else:
                user_messages.append(msg)

        kwargs: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": user_messages,
            "temperature": temperature,
        }
        if system_parts:
            kwargs["system"] = "\n".join(system_parts)

        import anthropic as _anthropic

        rate_wait = 60
        for attempt in range(4):
            try:
                response = self._ant_client.messages.create(**kwargs)
                return response.content[0].text
            except _anthropic.RateLimitError as e:
                if attempt == 3:
                    raise
                logger.warning(
                    "Anthropic rate limit (attempt %d/4) — waiting %ds. %s",
                    attempt + 1, rate_wait, e
                )
                time.sleep(rate_wait)
                rate_wait *= 2  # 60s → 120s → 240s
            except _anthropic.APIStatusError as e:
                # Retry transient server-side errors (500 Internal Server Error, 529 Overloaded)
                if e.status_code not in (500, 529) or attempt == 3:
                    raise
                retry_wait = 10 * (2 ** attempt)  # 10s → 20s → 40s
                logger.warning(
                    "Anthropic API %d (attempt %d/4) — waiting %ds before retry. %s",
                    e.status_code, attempt + 1, retry_wait, e
                )
                time.sleep(retry_wait)

    def _chat_openai(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        response_format: Optional[Dict]
    ) -> str:
        """Call an OpenAI-compatible API (Ollama, etc.)."""
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            kwargs["response_format"] = response_format
        if self._is_ollama() and self._num_ctx:
            kwargs["extra_body"] = {"options": {"num_ctx": self._num_ctx}}

        response = self.client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content
        # Strip <think>…</think> blocks some models include
        content = re.sub(r'<think>[\s\S]*?</think>', '', content).strip()
        return content
