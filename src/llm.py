"""Asynchronous OpenAI-compatible streaming LLM client with bounded 12-message history."""

from __future__ import annotations

import asyncio
from collections import deque
import json
import logging
from typing import Any, Protocol

import aiohttp

from src.config import Config, MAX_HISTORY_LIMIT

logger = logging.getLogger(__name__)


class InputSource(Protocol):
    """Hook for user input (console text or microphone STT)."""

    async def get_input(self) -> str | None:
        ...


class OutputSink(Protocol):
    """Hook for assistant output (console, GUI, or streaming TTS)."""

    async def on_start(self) -> None:
        ...

    async def on_token(self, token: str) -> None:
        ...

    async def on_finish(self, full_text: str) -> None:
        ...

    async def on_error(self, message: str) -> None:
        ...

    async def on_info(self, message: str) -> None:
        ...


class AssistantClient:
    """Streaming chat client with bounded history (max 12 messages) and 429/503 retries."""

    def __init__(
        self,
        config: Config,
        session: aiohttp.ClientSession,
        output: OutputSink,
    ) -> None:
        self._config = config
        self._session = session
        self._output = output
        history_cap = min(config.max_history_messages, MAX_HISTORY_LIMIT)
        self._history: deque[dict[str, str]] = deque(maxlen=history_cap)
        self._active_task: asyncio.Task[Any] | None = None
        if hasattr(output, "bind_cancel_callback"):
            output.bind_cancel_callback(self.cancel_active)

    def cancel_active(self) -> None:
        """Cancel the in-flight streaming HTTP request, if any."""
        if self._active_task is not None and not self._active_task.done():
            self._active_task.cancel()

    def clear_history(self) -> None:
        """Clear bounded conversation history."""
        self._history.clear()

    def _build_messages(self, user_text: str) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if self._config.system_prompt:
            messages.append({"role": "system", "content": self._config.system_prompt})
        messages.extend(self._history)
        messages.append({"role": "user", "content": user_text})
        return messages

    @staticmethod
    def _format_http_error(status: int, raw_body: bytes, retry_after: str | None) -> str:
        text = raw_body.decode("utf-8", errors="replace").strip()
        detail = text
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                err = parsed.get("error")
                if isinstance(err, dict) and err.get("message"):
                    detail = str(err["message"])
                elif isinstance(parsed.get("message"), str):
                    detail = parsed["message"]
        except json.JSONDecodeError:
            pass

        if status == 429:
            hint = f" (Retry-After: {retry_after}s)" if retry_after else ""
            return f"Rate limit exceeded (HTTP 429){hint}: {detail}"
        return f"HTTP {status}: {detail}"

    @staticmethod
    def _parse_sse_chunk(payload: dict[str, Any]) -> tuple[str, str | None]:
        if "error" in payload and isinstance(payload["error"], dict):
            msg = payload["error"].get("message") or str(payload["error"])
            return "", f"API stream error: {msg}"

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return "", None

        first = choices[0]
        if not isinstance(first, dict):
            return "", None

        finish_reason = first.get("finish_reason")
        if finish_reason in ("content_filter", "safety"):
            return "", f"Response blocked by safety filter ({finish_reason})."

        delta = first.get("delta")
        if not isinstance(delta, dict):
            return "", None

        content = delta.get("content")
        return (content if isinstance(content, str) else ""), None

    async def _consume_sse_stream(
        self,
        response: aiohttp.ClientResponse,
        chunks: list[str],
    ) -> str | None:
        """Read SSE chunks from response, forwarding tokens; return error string or None."""
        async for raw_line in response.content:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue

            data = line[5:].strip()
            if data == "[DONE]":
                break

            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                continue

            if not isinstance(payload, dict):
                continue

            token, err = self._parse_sse_chunk(payload)
            if err:
                return err
            if token:
                chunks.append(token)
                await self._output.on_token(token)
        return None

    async def _stream_once(
        self,
        model_name: str,
        user_text: str,
        headers: dict[str, str],
        messages: list[dict[str, str]],
    ) -> tuple[str | None, int | None, str | None]:
        """Attempt one streaming request. Returns `(reply_or_none, retry_status, error_msg)`."""
        body = {"model": model_name, "messages": messages, "stream": True}
        chunks: list[str] = []
        started = False

        try:
            async with self._session.post(
                self._config.endpoint_url,
                headers=headers,
                json=body,
                proxy=self._config.proxy_url,
            ) as response:
                if response.status != 200:
                    err_bytes = await response.content.read(2048)
                    msg = self._format_http_error(
                        response.status,
                        err_bytes,
                        response.headers.get("Retry-After"),
                    )
                    logger.error("LLM API error (%s): %s", model_name, msg)
                    retry_status = response.status if response.status in (429, 503) else None
                    return None, retry_status, msg

                await self._output.on_start()
                started = True
                stream_error = await self._consume_sse_stream(response, chunks)

            full_reply = "".join(chunks)
            await self._output.on_finish(full_reply)

            if stream_error:
                logger.error("LLM stream error: %s", stream_error)
                return None, None, stream_error

            if self._history.maxlen:
                self._history.append({"role": "user", "content": user_text})
                self._history.append({"role": "assistant", "content": full_reply})
            return full_reply, None, None

        except asyncio.CancelledError:
            if started:
                await self._output.on_finish("".join(chunks))
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            logger.error("LLM network/timeout error (%s): %s", model_name, exc)
            if started:
                await self._output.on_finish("".join(chunks))
                return None, None, f"Network error: {exc}"
            return None, 504, f"Network error: {exc}"

    async def send_message(self, user_text: str) -> str | None:
        """Stream a chat completion with retries/fallback; returns reply or None on error."""
        headers = {
            "Authorization": f"Bearer {self._config.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        messages = self._build_messages(user_text)
        models = [self._config.llm_model]
        if self._config.fallback_model and self._config.fallback_model != self._config.llm_model:
            models.append(self._config.fallback_model)

        retry_delays = (0.8, 1.5)
        self._active_task = asyncio.current_task()
        last_error: str | None = None

        try:
            for model_idx, model_name in enumerate(models):
                if model_idx > 0:
                    await self._output.on_info(
                        f"Primary model unavailable; falling back to {model_name}..."
                    )

                for attempt in range(len(retry_delays) + 1):
                    reply, retry_status, err_msg = await self._stream_once(
                        model_name, user_text, headers, messages
                    )
                    if reply is not None:
                        return reply

                    last_error = err_msg
                    if retry_status is None:
                        await self._output.on_error(last_error or "Unknown error")
                        return None

                    if attempt < len(retry_delays):
                        await asyncio.sleep(retry_delays[attempt])

            if last_error:
                await self._output.on_error(last_error)
            return None
        except asyncio.CancelledError:
            return None
        finally:
            self._active_task = None
