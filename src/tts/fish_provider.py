"""Fish Audio TTS provider (POST https://api.fish.audio/v1/tts)."""

from __future__ import annotations

import asyncio
import logging

import aiohttp

from src.tts.base import BaseTTS

logger = logging.getLogger(__name__)

FISH_TTS_URL = "https://api.fish.audio/v1/tts"


class FishAudioProvider(BaseTTS):
    """Synthesizes speech via Fish Audio REST API."""

    def __init__(
        self,
        api_key: str,
        voice_id: str = "",
        model: str = "speech-1.6",
        proxy_url: str | None = None,
    ) -> None:
        self._api_key = api_key
        self._voice_id = voice_id.strip()
        self._model = model.strip()
        self._proxy_url = proxy_url

    async def _synthesize_impl(self, cleaned_text: str) -> bytes | None:
        if not self._api_key:
            logger.error("FishAudioProvider missing FISH_API_KEY.")
            return None

        headers: dict[str, str] = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self._model:
            headers["model"] = self._model

        payload: dict[str, str] = {
            "text": cleaned_text,
            "format": "mp3",
        }
        if self._voice_id:
            payload["reference_id"] = self._voice_id

        timeout = aiohttp.ClientTimeout(total=15, sock_connect=5, sock_read=15)
        try:
            async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
                async with session.post(
                    FISH_TTS_URL,
                    headers=headers,
                    json=payload,
                    proxy=self._proxy_url,
                ) as resp:
                    if resp.status != 200:
                        err = (await resp.content.read(512)).decode("utf-8", errors="replace").strip()
                        logger.error("Fish Audio API HTTP %s: %s", resp.status, err)
                        return None
                    data = await resp.read()
                    return data if data else None
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            logger.error("Fish Audio network error: %s", exc)
            return None
