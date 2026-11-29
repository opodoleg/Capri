"""Abstract base class for Capri TTS providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
import re

_MARKDOWN_STRIP_RE = re.compile(r"[*_`#>]+")


def clean_for_tts(text: str) -> str:
    """Strip Markdown formatting characters and normalize whitespace for TTS."""
    cleaned = _MARKDOWN_STRIP_RE.sub("", text)
    return " ".join(cleaned.split()).strip()


class BaseTTS(ABC):
    """Base interface for all Text-to-Speech providers."""

    async def synthesize(self, text: str) -> bytes | None:
        """Validate non-empty input, strip Markdown, and synthesize audio bytes."""
        if not text or not text.strip():
            return None
        cleaned = clean_for_tts(text)
        if not cleaned:
            return None
        return await self._synthesize_impl(cleaned)

    @abstractmethod
    async def _synthesize_impl(self, cleaned_text: str) -> bytes | None:
        """Provider-specific synthesis returning encoded audio bytes (WAV/MP3) or None."""
        ...
