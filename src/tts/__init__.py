"""Modular TTS package with provider factory, automatic EdgeTTS fallback, and streaming sink."""

from __future__ import annotations

import asyncio
import io
import logging
import re
import sys
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf

from src.audio_io import play_pcm_sync, resolve_output_device, stop_playback
from src.tts.base import BaseTTS, clean_for_tts
from src.tts.edge_provider import EdgeTTSProvider
from src.tts.fish_provider import FishAudioProvider
from src.tts.gemini_provider import GeminiTTSProvider

if TYPE_CHECKING:
    from src.config import Config

logger = logging.getLogger(__name__)

_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?;:\n])\s+|(?<=[.!?;:\n])$")

__all__ = [
    "BaseTTS",
    "EdgeTTSProvider",
    "FishAudioProvider",
    "GeminiTTSProvider",
    "FallbackTTS",
    "VoiceOutputSink",
    "clean_for_tts",
    "create_tts_provider",
]


class FallbackTTS(BaseTTS):
    """Wraps a primary TTS provider and falls back to EdgeTTSProvider on any failure."""

    def __init__(self, primary: BaseTTS, fallback: BaseTTS) -> None:
        self._primary = primary
        self._fallback = fallback

    async def _synthesize_impl(self, cleaned_text: str) -> bytes | None:
        try:
            audio = await self._primary.synthesize(cleaned_text)
            if audio:
                return audio
        except Exception as exc:
            logger.warning("Primary TTS provider failed (%s); falling back to EdgeTTS.", exc)

        logger.warning("Primary TTS returned empty/error; switching to EdgeTTS fallback.")
        return await self._fallback.synthesize(cleaned_text)


def create_tts_provider(config: Config) -> BaseTTS:
    """Create the configured TTS provider wrapped in an automatic EdgeTTS fallback."""
    edge = EdgeTTSProvider(voice=config.tts_voice)
    provider_name = config.tts_provider.strip().lower()

    if provider_name == "fish":
        primary: BaseTTS = FishAudioProvider(
            api_key=config.fish_api_key,
            voice_id=config.fish_voice_id,
            model=config.fish_model,
            proxy_url=config.proxy_url,
        )
        return FallbackTTS(primary=primary, fallback=edge)

    if provider_name == "gemini":
        primary = GeminiTTSProvider(
            api_key=config.api_key,
            model=config.tts_model,
            proxy_url=config.proxy_url,
        )
        return FallbackTTS(primary=primary, fallback=edge)

    return edge


class VoiceOutputSink:
    """Composes console streaming output with a bounded async TTS + playback pipeline."""

    def __init__(
        self,
        provider: BaseTTS | None = None,
        voice: str = "ru-RU-DmitryNeural",
        output_device: int | str | None = None,
        prefix: str = "Assistant: ",
        min_chunk_chars: int = 25,
    ) -> None:
        self._provider: BaseTTS = provider or EdgeTTSProvider(voice=voice)
        self._output_device: int | str | None = output_device
        self._prefix = prefix
        self._min_chunk_chars = min_chunk_chars

        self._buffer: list[str] = []
        self._text_queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=16)
        self._audio_queue: asyncio.Queue[tuple[np.ndarray, int] | None] = asyncio.Queue(maxsize=3)

        self._interrupt_event = asyncio.Event()
        self._tts_task: asyncio.Task[None] | None = None
        self._player_task: asyncio.Task[None] | None = None
        self._is_speaking = False

    @property
    def is_speaking(self) -> bool:
        """True while TTS synthesis or audio playback is active."""
        return self._is_speaking

    def set_output_device(self, device: int | str | None) -> None:
        """Switch audio output device on the fly."""
        self._output_device = device

    @staticmethod
    def _drain_queue(queue: asyncio.Queue) -> None:
        while not queue.empty():
            try:
                item = queue.get_nowait()
                del item
                queue.task_done()
            except asyncio.QueueEmpty:
                break

    def interrupt(self) -> None:
        """Immediately stop playback, clear queues, and cancel active TTS/player tasks."""
        self._interrupt_event.set()
        self._is_speaking = False
        self._buffer.clear()
        stop_playback()
        self._drain_queue(self._text_queue)
        self._drain_queue(self._audio_queue)

        for task in (self._tts_task, self._player_task):
            if task is not None and not task.done():
                task.cancel()

    async def synthesize_text(self, text: str) -> tuple[np.ndarray, int] | None:
        """Synthesize text via configured provider and decode into PCM; skip blank text."""
        if not text or not text.strip():
            return None

        audio_bytes = await self._provider.synthesize(text)
        if not audio_bytes or self._interrupt_event.is_set():
            return None

        buf = io.BytesIO(audio_bytes)
        del audio_bytes
        try:
            pcm_data, samplerate = await asyncio.to_thread(sf.read, buf, dtype="float32")
            return pcm_data, int(samplerate)
        finally:
            buf.close()
            del buf

    async def _tts_worker(self) -> None:
        try:
            while not self._interrupt_event.is_set():
                text = await self._text_queue.get()
                try:
                    if text is None:
                        await self._audio_queue.put(None)
                        break

                    if self._interrupt_event.is_set() or not text or not text.strip():
                        continue

                    result = await self.synthesize_text(text)
                    if result is None:
                        continue

                    pcm_data, samplerate = result
                    if not self._interrupt_event.is_set():
                        await self._audio_queue.put((pcm_data, samplerate))
                    else:
                        del pcm_data
                finally:
                    self._text_queue.task_done()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            if not self._interrupt_event.is_set():
                logger.error("TTS worker error: %s", exc)
                try:
                    self._audio_queue.put_nowait(None)
                except asyncio.QueueFull:
                    pass

    async def _player_worker(self) -> None:
        try:
            while not self._interrupt_event.is_set():
                item = await self._audio_queue.get()
                try:
                    if item is None:
                        break
                    pcm_data, samplerate = item
                    try:
                        if not self._interrupt_event.is_set():
                            dev_idx = resolve_output_device(self._output_device)
                            await asyncio.to_thread(
                                play_pcm_sync, pcm_data, samplerate, dev_idx
                            )
                    finally:
                        del pcm_data
                finally:
                    self._audio_queue.task_done()
        except asyncio.CancelledError:
            pass
        finally:
            self._is_speaking = False

    async def on_start(self) -> None:
        print(self._prefix, end="", flush=True)
        self._interrupt_event.clear()
        self._buffer.clear()
        self._drain_queue(self._text_queue)
        self._drain_queue(self._audio_queue)

        self._is_speaking = True
        self._tts_task = asyncio.create_task(self._tts_worker(), name="tts-worker")
        self._player_task = asyncio.create_task(self._player_worker(), name="player-worker")

    async def on_token(self, token: str) -> None:
        print(token, end="", flush=True)
        if self._interrupt_event.is_set():
            return

        self._buffer.append(token)
        joined = "".join(self._buffer)
        if len(joined) < self._min_chunk_chars:
            return

        parts = _CLAUSE_SPLIT_RE.split(joined)
        if len(parts) <= 1:
            return

        remainder = parts.pop()
        self._buffer = [remainder] if remainder else []

        for part in parts:
            cleaned = clean_for_tts(part)
            if cleaned and not self._interrupt_event.is_set():
                await self._text_queue.put(cleaned)

    async def on_finish(self, full_text: str) -> None:
        print(flush=True)

        if not self._interrupt_event.is_set():
            tail = clean_for_tts("".join(self._buffer))
            self._buffer.clear()
            if tail:
                await self._text_queue.put(tail)
            await self._text_queue.put(None)

        for task in (self._tts_task, self._player_task):
            if task is not None:
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        self._tts_task = None
        self._player_task = None
        self._is_speaking = False

    async def on_error(self, message: str) -> None:
        self.interrupt()
        print(f"\n[Error] {message}", file=sys.stderr, flush=True)

    async def on_info(self, message: str) -> None:
        print(f"[Info] {message}", flush=True)
