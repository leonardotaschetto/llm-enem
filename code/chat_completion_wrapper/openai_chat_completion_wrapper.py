"""Chat-completions wrapper for OpenAI and OpenAI-compatible APIs.

Works with the current OpenAI models (GPT-6 family) and with compatible
providers such as Maritaca AI (S5 family) and DeepSeek (V4 family),
which only need a different ``base_url`` and API key. One quirk:
DeepSeek names the output cap ``max_tokens`` instead of
``max_completion_tokens`` (see ``max_tokens_field``).

Notes on current reasoning models:
- ``max_tokens`` was replaced by ``max_completion_tokens``, and the cap
  covers reasoning tokens as well as the visible answer, so it needs to
  be considerably larger than the old 1024.
- ``temperature``/``top_p``/penalties are not accepted (only the default
  sampling is), so they are not sent by default. Use ``reasoning_effort``
  to control how much the model thinks instead of ``temperature=0``.
"""

import dataclasses
import os
from typing import Callable

import openai
from openai import OpenAI

from chat_completion_wrapper import ChatMessage, AuthenticationError
from logger import logger


class OpenAIChatCompletionWrapper:
    def __init__(
        self,
        model: str,
        log: bool = True,
        openai_api_key: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        reasoning_effort: str | None = None,
        max_completion_tokens: int = 8192,
        max_tokens_field: str = "max_completion_tokens",
        timeout: float = 120,
        max_retries: int = 5,
        client=None,
    ) -> None:
        self.model = model
        self.log = log
        self.base_url = base_url
        self.reasoning_effort = reasoning_effort
        self.max_completion_tokens = max_completion_tokens
        self.max_tokens_field = max_tokens_field
        self.messages: list[ChatMessage] = []
        # Metadata of the most recent completion (token usage, finish
        # reason, model id actually served), for cost/latency reporting.
        self.last_usage = None
        self.last_finish_reason = None
        self.last_model = None

        if client is not None:
            self.client = client
        else:
            key = api_key or openai_api_key or os.environ.get("OPENAI_API_KEY")
            if not key:
                raise AuthenticationError(
                    "No API key provided. Set the provider's API key "
                    "environment variable (e.g. OPENAI_API_KEY or "
                    "MARITACA_API_KEY) or pass api_key explicitly."
                )
            # The SDK retries rate-limit/connection/server errors with
            # exponential backoff, replacing the old hand-rolled loop.
            self.client = OpenAI(
                api_key=key,
                base_url=base_url,
                timeout=timeout,
                max_retries=max_retries,
            )

    def check_api_key(self):
        """Validate the key against the provider (OpenAI only).

        Not called automatically: some OpenAI-compatible providers do not
        expose a models endpoint, and an invalid key surfaces as an
        AuthenticationError on the first completion anyway.
        """
        try:
            self.client.models.list()
        except openai.AuthenticationError as e:
            raise AuthenticationError from e

    def new_session(self, system_content: str | None = None, messages: list[ChatMessage] | None = None):
        self.messages: list[ChatMessage] = []

        if self.log:
            logger(content=" --- NEW CHAT COMPLETION SESSION --- ")

        if system_content is not None:
            assert messages is None
            self.messages.append(ChatMessage(role="system", content=system_content))
            if self.log:
                logger(content=self.messages[-1])

        elif messages is not None:
            self.messages = messages
            if self.log:
                for msg in self.messages:
                    logger(content=msg)

    def _generation_params(self, kwargs: dict) -> dict:
        params = {
            "model": self.model,
            self.max_tokens_field: self.max_completion_tokens,
        }
        if self.reasoning_effort is not None:
            params["reasoning_effort"] = self.reasoning_effort
        params.update(kwargs)  # explicit call-site params win
        return params

    def __call__(self, message: str, post_process: Callable[[str], str] | None = None, **kwargs) -> str:
        self.messages.append(ChatMessage(role="user", content=message))
        if self.log:
            logger(content=self.messages[-1])

        try:
            completion = self.client.chat.completions.create(
                messages=[dataclasses.asdict(msg) for msg in self.messages],
                **self._generation_params(kwargs),
            )
        except openai.AuthenticationError as e:
            raise AuthenticationError from e

        choice = completion.choices[0]
        self.last_usage = getattr(completion, "usage", None)
        self.last_finish_reason = choice.finish_reason
        self.last_model = getattr(completion, "model", None)
        result = choice.message.content
        if not result:
            # e.g. the reasoning tokens exhausted max_completion_tokens
            # before any visible answer was produced.
            raise RuntimeError(
                f"Model {self.model} returned an empty answer "
                f"(finish_reason={choice.finish_reason!r}). "
                "Try increasing max_completion_tokens or lowering "
                "reasoning_effort."
            )
        result = result.strip()

        if post_process is not None:
            if self.log:
                logger(
                    observation="assistant-before-post-process",
                    content=ChatMessage(role="assistant", content=result),
                )
            result = post_process(result)

        self.messages.append(ChatMessage(role="assistant", content=result))
        if self.log:
            logger(content=self.messages[-1])

        return result


# The wrapper is provider-agnostic (any OpenAI-compatible API); the old
# name is kept for backwards compatibility.
ChatCompletionWrapper = OpenAIChatCompletionWrapper
