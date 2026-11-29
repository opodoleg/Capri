"""Edge-TTS provider (free default Windows-friendly neural TTS)."""

from __future__ import annotations

import io
import logging

import edge_tts

from src.tts.base import BaseTTS

logger = logging.getLogger(__name__)


class EdgeTTSProvider(BaseTTS):
    """Synthesizes speech using Microsoft Edge's online neural TTS service."""

    def __init__(self, voice: str = "ru-RU-DmitryNeural") -> None:
        self._voice = voice

    async def _synthesize_impl(self, cleaned_text: str) -> bytes | None:
        communicate = edge_tts.Communicate(cleaned_text, voice=self._voice)
        buf = io.BytesIO()
        try:
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio":
                    buf.write(chunk["data"])
            data = buf.getvalue()
            return data if data else None
        except Exception as exc:
            logger.error("EdgeTTS synthesis error: %s", exc)
            return None
        finally:
            buf.close()
            del buf
