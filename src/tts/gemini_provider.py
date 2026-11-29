"""Gemini native audio TTS provider (response_modalities=['AUDIO'])."""

from __future__ import annotations

import asyncio
import base64
import logging

import aiohttp

from src.audio_io import pcm16_to_wav_bytes
from src.tts.base import BaseTTS

logger = logging.getLogger(__name__)


class GeminiTTSProvider(BaseTTS):
    """Synthesizes speech using Gemini's generateContent endpoint with AUDIO modality."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.8-flash-lite-tts",
        proxy_url: str | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._proxy_url = proxy_url

    @property
    def _endpoint_url(self) -> str:
        return (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._model}:generateContent?key={self._api_key}"
        )

    async def _synthesize_impl(self, cleaned_text: str) -> bytes | None:
        if not self._api_key:
            logger.error("GeminiTTSProvider missing GEMINI_API_KEY.")
            return None

        payload = {
            "contents": [{"parts": [{"text": cleaned_text}]}],
            "generationConfig": {
                "response_modalities": ["AUDIO"],
            },
        }
        timeout = aiohttp.ClientTimeout(total=15, sock_connect=5, sock_read=15)
        try:
            async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
                async with session.post(
                    self._endpoint_url,
                    json=payload,
                    proxy=self._proxy_url,
                ) as resp:
                    if resp.status != 200:
                        err = (await resp.content.read(512)).decode("utf-8", errors="replace").strip()
                        logger.error("Gemini TTS API HTTP %s: %s", resp.status, err)
                        return None
                    data = await resp.json()
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            logger.error("Gemini TTS network/parse error: %s", exc)
            return None

        try:
            parts = data["candidates"][0]["content"]["parts"]
            for part in parts:
                inline = part.get("inlineData") or part.get("inline_data")
                if isinstance(inline, dict) and inline.get("data"):
                    raw_audio = base64.b64decode(inline["data"])
                    mime = str(inline.get("mimeType") or inline.get("mime_type") or "").lower()
                    if "pcm" in mime or "l16" in mime:
                        return pcm16_to_wav_bytes(raw_audio, sample_rate=24000)
                    return raw_audio
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            logger.error("Gemini TTS unexpected response format: %s", exc)
        return None
