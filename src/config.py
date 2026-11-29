"""Configuration loader for Capri from `.env` and environment variables."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Callable, TypeVar

from dotenv import load_dotenv

T = TypeVar("T", int, float)

DEFAULT_API_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_STT_API_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_STT_MODEL = "whisper-large-v3-turbo"
DEFAULT_LLM_MODEL = "mistral-small-latest"
DEFAULT_TTS_PROVIDER = "edge"
DEFAULT_TTS_MODEL = "gemini-3.8-flash-lite-tts"
DEFAULT_TTS_VOICE = "ru-RU-DmitryNeural"
DEFAULT_FISH_MODEL = "s2.1-pro-free"
DEFAULT_WHISPER_MODEL = "small"
DEFAULT_STT_MODE = "groq"
DEFAULT_VAD_MIN_RMS = 0.015
MAX_HISTORY_LIMIT = 12

_STT_MODE_ALIASES = {
    "groq": "groq",
    "openai_whisper": "groq",
    "cloud": "groq",
    "gemini_audio": "gemini_audio",
    "whisper": "whisper",
}


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_str(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip() or default


def _parse_non_negative(name: str, default: T, cast: Callable[[str], T]) -> T:
    raw = os.getenv(name, str(default)).strip()
    try:
        val = cast(raw)
        if val < 0:
            raise ValueError
        return val
    except ValueError as exc:
        raise ValueError(f"{name} must be non-negative, got: {raw!r}") from exc


@dataclass(frozen=True, slots=True)
class Config:
    """Runtime configuration loaded from `.env`."""

    api_key: str
    stt_model: str = DEFAULT_STT_MODEL
    llm_model: str = DEFAULT_LLM_MODEL
    tts_model: str = DEFAULT_TTS_MODEL
    system_prompt: str = "You are a concise, helpful real-time desktop voice assistant."
    max_history_messages: int = MAX_HISTORY_LIMIT
    api_base_url: str = DEFAULT_API_BASE_URL
    fallback_model: str = ""
    proxy_url: str | None = None
    stt_mode: str = DEFAULT_STT_MODE
    stt_api_base_url: str = ""
    stt_api_key: str = ""
    tts_provider: str = DEFAULT_TTS_PROVIDER
    tts_voice: str = DEFAULT_TTS_VOICE
    fish_api_key: str = ""
    fish_voice_id: str = ""
    fish_model: str = DEFAULT_FISH_MODEL
    whisper_model: str = DEFAULT_WHISPER_MODEL
    voice_mode: bool = True
    barge_in_enabled: bool = False
    vad_min_rms: float = DEFAULT_VAD_MIN_RMS
    wake_words: tuple[str, ...] = ()
    mic_device: str | None = None
    audio_output_device: str | None = None

    @property
    def endpoint_url(self) -> str:
        """Return the full `/chat/completions` endpoint URL."""
        base = self.api_base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    @property
    def stt_endpoint_url(self) -> str:
        """Return the full STT endpoint URL based on `stt_mode`."""
        if self.stt_mode == "gemini_audio":
            base = (self.stt_api_base_url or self.api_base_url).rstrip("/")
            if base.endswith("/chat/completions"):
                return base
            return f"{base}/chat/completions"

        base = (self.stt_api_base_url or DEFAULT_STT_API_BASE_URL).rstrip("/")
        if base.endswith("/audio/transcriptions"):
            return base
        return f"{base}/audio/transcriptions"

    @property
    def resolved_stt_api_key(self) -> str:
        """Return STT API key, falling back to primary API key."""
        return self.stt_api_key or self.api_key

    @classmethod
    def from_env(cls) -> Config:
        """Load and validate configuration from `.env` and process environment."""
        load_dotenv()

        api_key = (
            os.getenv("LLM_API_KEY", "").strip()
            or os.getenv("GEMINI_API_KEY", "").strip()
        )
        if not api_key:
            raise ValueError(
                "Missing required environment variable: LLM_API_KEY (or GEMINI_API_KEY). "
                "Check your .env file."
            )

        api_base_url = _env_str("API_BASE_URL", DEFAULT_API_BASE_URL).rstrip("/")
        stt_model = _env_str("STT_MODEL", DEFAULT_STT_MODEL)
        llm_model = (
            os.getenv("LLM_MODEL", "").strip()
            or os.getenv("GEMINI_MODEL", DEFAULT_LLM_MODEL).strip()
            or DEFAULT_LLM_MODEL
        )
        tts_model = _env_str("TTS_MODEL", DEFAULT_TTS_MODEL)
        fallback_model = os.getenv("FALLBACK_MODEL", "").strip()
        proxy_url = os.getenv("PROXY_URL", "").strip() or None
        system_prompt = os.getenv(
            "SYSTEM_PROMPT",
            "You are a concise, helpful real-time desktop voice assistant.",
        ).strip()

        max_history = min(MAX_HISTORY_LIMIT, _parse_non_negative("MAX_HISTORY_MESSAGES", MAX_HISTORY_LIMIT, int))

        raw_stt_mode = _env_str("STT_MODE", DEFAULT_STT_MODE).lower()
        stt_mode = _STT_MODE_ALIASES.get(raw_stt_mode)
        if stt_mode is None:
            raise ValueError(
                f"STT_MODE must be 'groq', 'gemini_audio', or 'whisper', got: {raw_stt_mode!r}"
            )

        default_stt_base = DEFAULT_STT_API_BASE_URL if stt_mode == "groq" else ""
        stt_api_base_url = (
            os.getenv("STT_API_BASE_URL", default_stt_base).strip().rstrip("/")
            or default_stt_base
        )
        stt_api_key = os.getenv("STT_API_KEY", "").strip()
        tts_provider = _env_str("TTS_PROVIDER", DEFAULT_TTS_PROVIDER).lower()
        if tts_provider not in ("edge", "fish", "gemini"):
            raise ValueError(
                f"TTS_PROVIDER must be 'edge', 'fish', or 'gemini', got: {tts_provider!r}"
            )
        tts_voice = _env_str("TTS_VOICE", DEFAULT_TTS_VOICE)
        fish_api_key = os.getenv("FISH_API_KEY", "").strip()
        fish_voice_id = os.getenv("FISH_VOICE_ID", "").strip()
        fish_model = _env_str("FISH_MODEL", DEFAULT_FISH_MODEL)
        whisper_model = _env_str("WHISPER_MODEL", DEFAULT_WHISPER_MODEL)
        voice_mode = _parse_bool_env("VOICE_MODE", True)
        barge_in_enabled = _parse_bool_env("BARGE_IN_ENABLED", False)
        vad_min_rms = _parse_non_negative("VAD_MIN_RMS", DEFAULT_VAD_MIN_RMS, float)

        raw_wake = os.getenv("WAKE_WORDS", "")
        wake_words = tuple(w.strip().lower() for w in raw_wake.split(",") if w.strip())
        mic_device = os.getenv("MIC_DEVICE", "").strip() or None
        audio_output_device = os.getenv("AUDIO_OUTPUT_DEVICE", "").strip() or None

        return cls(
            api_key=api_key,
            stt_model=stt_model,
            llm_model=llm_model,
            tts_model=tts_model,
            system_prompt=system_prompt,
            max_history_messages=max_history,
            api_base_url=api_base_url,
            fallback_model=fallback_model,
            proxy_url=proxy_url,
            stt_mode=stt_mode,
            stt_api_base_url=stt_api_base_url,
            stt_api_key=stt_api_key,
            tts_provider=tts_provider,
            tts_voice=tts_voice,
            fish_api_key=fish_api_key,
            fish_voice_id=fish_voice_id,
            fish_model=fish_model,
            whisper_model=whisper_model,
            voice_mode=voice_mode,
            barge_in_enabled=barge_in_enabled,
            vad_min_rms=vad_min_rms,
            wake_words=wake_words,
            mic_device=mic_device,
            audio_output_device=audio_output_device,
        )
