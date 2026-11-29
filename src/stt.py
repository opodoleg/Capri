"""Speech-to-Text (cloud Gemini audio or lazy offline Whisper) with error resilience."""

from __future__ import annotations

import asyncio
import base64
import logging
import re
from typing import Any

import aiohttp
import numpy as np

from src.audio_io import MicrophoneVADCapture, normalize_pcm16, pcm16_to_wav_bytes

logger = logging.getLogger(__name__)

_STT_SYSTEM_PROMPT = (
    "Transcribe the user's Russian speech verbatim. Output ONLY the exact spoken text "
    "without commentary, answers, or formatting. If the audio contains only noise, "
    "music, or unintelligible sounds, output an empty string."
)

_HALLUCINATION_SUBSTRINGS = (
    "спокойная музыка",
    "напряженная музыка",
    "опряженная музыка",
    "добавляем в субтитры",
    "субтитры",
    "продолжение следует",
    "благодарю за просмотр",
)
_HALLUCINATION_EXACT = frozenset({"благодарю", "спасибо", "субтитры"})


def is_hallucination(text: str) -> bool:
    """Return True if transcribed text matches known Whisper subtitle hallucinations."""
    normalized = re.sub(r"[^\w\s]", "", text.lower()).strip()
    if not normalized:
        return True
    if normalized in _HALLUCINATION_EXACT:
        return True
    return any(phrase in normalized for phrase in _HALLUCINATION_SUBSTRINGS)


def extract_wake_command(text: str, wake_words: tuple[str, ...]) -> str | None:
    """If wake_words is set, require a wake word and strip it; return None if no command."""
    if not wake_words:
        return text
    escaped = "|".join(re.escape(w) for w in wake_words)
    pattern = re.compile(rf"(?i)(?:^|\b)(?:{escaped})(?:\b|$)")
    match = pattern.search(text)
    if not match:
        return None
    before = text[: match.start()].rstrip(" ,.:;!-\t\n")
    after = text[match.end() :].lstrip(" ,.:;!-\t\n")
    cleaned = " ".join(f"{before} {after}".split())
    return cleaned if cleaned else None


class STTTranscriber:
    """Transcribes 16 kHz mono PCM via Groq, Gemini audio, or offline Whisper."""

    def __init__(
        self,
        stt_mode: str = "groq",
        stt_model: str = "whisper-large-v3-turbo",
        stt_endpoint_url: str = "",
        stt_api_key: str = "",
        proxy_url: str | None = None,
        whisper_model: str = "small",
        language: str = "ru",
        wake_words: tuple[str, ...] = (),
    ) -> None:
        self._stt_mode = stt_mode
        self._stt_model = stt_model
        self._stt_endpoint_url = stt_endpoint_url
        self._stt_api_key = stt_api_key
        self._proxy_url = proxy_url
        self._whisper_model_name = whisper_model
        self._language = language
        self._wake_words = tuple(w.strip().lower() for w in wake_words if w.strip())
        self._wake_filter_enabled = bool(self._wake_words)
        self._whisper: Any = None

    def set_wake_filter_enabled(self, enabled: bool) -> None:
        if enabled and not self._wake_words:
            self._wake_words = ("капри",)
        self._wake_filter_enabled = enabled

    def _ensure_whisper(self) -> Any:
        if self._whisper is None:
            from faster_whisper import WhisperModel

            self._whisper = WhisperModel(
                self._whisper_model_name,
                device="cpu",
                compute_type="int8",
            )
        return self._whisper

    def _transcribe_whisper_sync(self, pcm_bytes: bytes) -> str | None:
        try:
            model = self._ensure_whisper()
            norm_pcm = normalize_pcm16(pcm_bytes)
            del pcm_bytes
            audio_np = np.frombuffer(norm_pcm, dtype=np.int16).astype(np.float32) / 32768.0
            del norm_pcm
            try:
                segments, _info = model.transcribe(
                    audio_np,
                    language=self._language,
                    beam_size=1,
                    vad_filter=True,
                    no_speech_threshold=0.65,
                    log_prob_threshold=-1.0,
                    condition_on_previous_text=False,
                )
                return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            finally:
                del audio_np
        except Exception as exc:
            logger.error("Whisper STT error: %s", exc)
            return None

    async def _transcribe_groq(self, pcm_bytes: bytes) -> str | None:
        """Transcribe 16-bit 16 kHz mono PCM via Groq /audio/transcriptions multipart POST."""
        norm_pcm = normalize_pcm16(pcm_bytes)
        del pcm_bytes
        wav_bytes = pcm16_to_wav_bytes(norm_pcm, 16000)
        del norm_pcm

        form = aiohttp.FormData()
        form.add_field("file", wav_bytes, filename="audio.wav", content_type="audio/wav")
        form.add_field("model", self._stt_model)
        form.add_field("language", self._language)
        form.add_field("response_format", "json")

        headers = {"Authorization": f"Bearer {self._stt_api_key}"}
        timeout = aiohttp.ClientTimeout(total=10, sock_connect=5, sock_read=10)
        try:
            async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
                async with session.post(
                    self._stt_endpoint_url,
                    headers=headers,
                    data=form,
                    proxy=self._proxy_url,
                ) as resp:
                    if resp.status != 200:
                        body = (await resp.content.read(1024)).decode("utf-8", errors="replace").strip()
                        logger.error("Groq STT API error HTTP %s: %s", resp.status, body)
                        return None
                    data = await resp.json()
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            logger.error("Groq STT network/parse error: %s", exc)
            return None
        finally:
            del wav_bytes

        text = data.get("text") if isinstance(data, dict) else None
        return text.strip() if isinstance(text, str) else None

    async def _transcribe_cloud(self, pcm_bytes: bytes) -> str | None:
        norm_pcm = normalize_pcm16(pcm_bytes)
        del pcm_bytes
        wav_bytes = pcm16_to_wav_bytes(norm_pcm, 16000)
        del norm_pcm
        b64_audio = base64.b64encode(wav_bytes).decode("ascii")
        del wav_bytes

        headers = {
            "Authorization": f"Bearer {self._stt_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._stt_model,
            "stream": False,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": _STT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": b64_audio, "format": "wav"},
                        }
                    ],
                },
            ],
        }
        del b64_audio

        timeout = aiohttp.ClientTimeout(total=10, sock_connect=5, sock_read=10)
        try:
            async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
                async with session.post(
                    self._stt_endpoint_url,
                    headers=headers,
                    json=payload,
                    proxy=self._proxy_url,
                ) as resp:
                    if resp.status != 200:
                        body = (await resp.content.read(1024)).decode("utf-8", errors="replace").strip()
                        logger.error("STT API error HTTP %s: %s", resp.status, body)
                        return None
                    data = await resp.json()
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            logger.error("STT network/parse error: %s", exc)
            return None
        finally:
            del payload

        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices:
            return None
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        return content.strip() if isinstance(content, str) else None

    def post_process(self, text: str | None) -> str | None:
        """Apply hallucination and wake-word filters; return None if empty or rejected."""
        if not text or not text.strip():
            return None
        clean = text.strip()
        if is_hallucination(clean):
            return None
        if self._wake_filter_enabled:
            return extract_wake_command(clean, self._wake_words)
        return clean

    async def transcribe(self, pcm_bytes: bytes) -> str | None:
        """Transcribe PCM audio bytes and return cleaned text or None."""
        if self._stt_mode == "whisper":
            raw = await asyncio.to_thread(self._transcribe_whisper_sync, pcm_bytes)
        elif self._stt_mode == "gemini_audio":
            raw = await self._transcribe_cloud(pcm_bytes)
        else:
            raw = await self._transcribe_groq(pcm_bytes)
        return self.post_process(raw)


class VoiceInputSource:
    """Combines MicrophoneVADCapture and STTTranscriber into an InputSource."""

    def __init__(
        self,
        capture: MicrophoneVADCapture,
        transcriber: STTTranscriber,
    ) -> None:
        self._capture = capture
        self._transcriber = transcriber

    def set_muted(self, muted: bool) -> None:
        self._capture.set_muted(muted)

    def set_mic_device(self, device: int | str | None) -> None:
        self._capture.set_mic_device(device)

    def set_wake_filter_enabled(self, enabled: bool) -> None:
        self._transcriber.set_wake_filter_enabled(enabled)

    def stop(self) -> None:
        self._capture.stop()

    async def get_input(self) -> str | None:
        loop = asyncio.get_running_loop()
        while not self._capture.is_stopped:
            if self._capture.is_muted:
                await asyncio.sleep(0.1)
                continue

            pcm_bytes = await asyncio.to_thread(self._capture.capture_utterance_sync, loop)
            if pcm_bytes is None:
                return None
            if not pcm_bytes:
                continue

            text = await self._transcriber.transcribe(pcm_bytes)
            del pcm_bytes
            if text:
                print(f"\nYou (voice): {text}", flush=True)
                return text
        return None
