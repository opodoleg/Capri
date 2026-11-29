"""Windows audio capture (VAD + native-rate downsampling) and playback helpers."""

from __future__ import annotations

import asyncio
from collections import deque
import io
import threading
from typing import Any, Callable
import wave

import numpy as np
import sounddevice as sd
import webrtcvad


def normalize_pcm16(pcm_bytes: bytes) -> bytes:
    """Normalize 16-bit mono PCM peak level toward 0.9 FS without clipping."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    if len(samples) == 0:
        return pcm_bytes
    peak = int(np.max(np.abs(samples)))
    if peak <= 0:
        return pcm_bytes
    target_peak = 29491  # ~0.9 * 32767
    if peak < target_peak:
        gain = min(4.0, target_peak / peak)
        scaled = np.clip(samples.astype(np.float32) * gain, -32768.0, 32767.0).astype(np.int16)
        return scaled.tobytes()
    return pcm_bytes


def downsample_to_16k(frame_bytes: bytes, src_rate: int, target_samples: int = 480) -> bytes:
    """Downsample mono int16 PCM frame from native sample rate to 16 kHz."""
    if src_rate == 16000:
        return frame_bytes
    samples = np.frombuffer(frame_bytes, dtype=np.int16)
    if src_rate == 48000 and len(samples) == target_samples * 3:
        decimated = samples.reshape(target_samples, 3).mean(axis=1)
        return decimated.astype(np.int16).tobytes()
    x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_samples, endpoint=False)
    resampled = np.interp(x_new, x_old, samples.astype(np.float32))
    return np.clip(resampled, -32768.0, 32767.0).astype(np.int16).tobytes()


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Encode 16-bit mono PCM into an in-memory WAV buffer."""
    buf = io.BytesIO()
    try:
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)
        return buf.getvalue()
    finally:
        buf.close()
        del buf


def _list_devices(channel_key: str) -> list[tuple[int, str]]:
    """Return `(index, name)` pairs for audio devices with channels > 0."""
    devices: list[tuple[int, str]] = []
    try:
        for idx, dev in enumerate(sd.query_devices()):
            if dev.get(channel_key, 0) > 0:
                devices.append((idx, str(dev.get("name", f"Device {idx}"))))
    except Exception:
        pass
    return devices


def _resolve_device(
    device: int | str | None,
    devices_fn: Callable[[], list[tuple[int, str]]],
) -> int | None:
    """Resolve an audio device index from an int index or name substring."""
    if device is None:
        return None
    if isinstance(device, int):
        return device
    s = device.strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    needle = s.lower()
    for idx, name in devices_fn():
        if needle in name.lower():
            return idx
    return None


def list_input_devices() -> list[tuple[int, str]]:
    """Return available Windows microphone input `(index, name)` pairs."""
    return _list_devices("max_input_channels")


def list_output_devices() -> list[tuple[int, str]]:
    """Return available Windows speaker/headphone output `(index, name)` pairs."""
    return _list_devices("max_output_channels")


def resolve_output_device(device: int | str | None) -> int | None:
    """Resolve an output device index from an int index or name substring."""
    return _resolve_device(device, list_output_devices)


def play_pcm_sync(
    pcm_data: np.ndarray,
    samplerate: int,
    device: int | None = None,
) -> None:
    """Play a decoded PCM buffer synchronously via sounddevice."""
    sd.play(pcm_data, samplerate, device=device)
    sd.wait()


def stop_playback() -> None:
    """Immediately stop active sounddevice playback."""
    try:
        sd.stop()
    except Exception:
        pass


class MicrophoneVADCapture:
    """Captures native-rate Windows mic audio, downsamples to 16 kHz, and segments via VAD."""

    SAMPLE_RATE = 16000
    FRAME_MS = 30
    FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)

    def __init__(
        self,
        vad_aggressiveness: int = 3,
        min_rms: float = 0.015,
        barge_in_enabled: bool = False,
        mic_device: int | str | None = None,
        on_audio_level: Callable[[float], None] | None = None,
        is_speaking_fn: Callable[[], bool] | None = None,
        on_barge_in: Callable[[], None] | None = None,
    ) -> None:
        self._vad = webrtcvad.Vad(vad_aggressiveness)
        self._min_rms = min_rms
        self._barge_in_enabled = barge_in_enabled
        self._mic_device: int | str | None = mic_device
        self._on_audio_level = on_audio_level
        self._is_speaking_fn = is_speaking_fn
        self._on_barge_in = on_barge_in
        self._stop_event = threading.Event()
        self._muted_event = threading.Event()
        self._restart_stream_event = threading.Event()

    def set_muted(self, muted: bool) -> None:
        if muted:
            self._muted_event.set()
        else:
            self._muted_event.clear()

    def set_mic_device(self, device: int | str | None) -> None:
        self._mic_device = device
        self._restart_stream_event.set()

    def stop(self) -> None:
        self._stop_event.set()

    @property
    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    @property
    def is_muted(self) -> bool:
        return self._muted_event.is_set()

    def _resolve_device_and_rate(self) -> tuple[int | None, int]:
        dev_idx = _resolve_device(self._mic_device, list_input_devices)
        try:
            info = sd.query_devices(dev_idx, "input")
            native_sr = int(info.get("default_samplerate", 16000))
            if native_sr not in (16000, 32000, 44100, 48000):
                native_sr = 48000
        except Exception:
            native_sr = 16000
        return dev_idx, native_sr

    def capture_utterance_sync(self, loop: asyncio.AbstractEventLoop) -> bytes | None:
        """Capture one speech utterance; returns `None` on stop, `b''` on mute/restart."""
        if self._stop_event.is_set():
            return None
        if self._muted_event.is_set():
            return b""

        self._restart_stream_event.clear()
        dev_idx, native_sr = self._resolve_device_and_rate()
        native_block = int(native_sr * self.FRAME_MS / 1000)

        pre_roll: deque[bytes] = deque(maxlen=18)  # ~540 ms
        voiced_frames: list[bytes] = []
        in_speech = False
        speech_streak = 0
        silence_streak = 0

        trigger_frames = 3
        silence_limit = 30         # ~900 ms
        min_utterance_frames = 15  # ~450 ms
        max_utterance_frames = 1000

        with sd.RawInputStream(
            device=dev_idx,
            samplerate=native_sr,
            channels=1,
            dtype="int16",
            blocksize=native_block,
        ) as stream:
            while True:
                if self._stop_event.is_set():
                    return None
                if self._muted_event.is_set() or self._restart_stream_event.is_set():
                    return b""

                raw_data, _overflowed = stream.read(native_block)
                frame = downsample_to_16k(bytes(raw_data), native_sr, self.FRAME_SAMPLES)

                speaking = bool(self._is_speaking_fn and self._is_speaking_fn())
                if speaking and not self._barge_in_enabled:
                    speech_streak = 0
                    pre_roll.clear()
                    if not in_speech:
                        if self._on_audio_level is not None:
                            self._on_audio_level(0.0)
                        continue

                samples = np.frombuffer(frame, dtype=np.int16)
                rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2))) / 32768.0
                if self._on_audio_level is not None:
                    self._on_audio_level(min(1.0, rms * 6.0))

                is_speech = (rms >= self._min_rms) and self._vad.is_speech(
                    frame, self.SAMPLE_RATE
                )

                if not in_speech:
                    pre_roll.append(frame)
                    if is_speech:
                        speech_streak += 1
                        if speech_streak >= trigger_frames:
                            in_speech = True
                            silence_streak = 0
                            voiced_frames.extend(pre_roll)
                            pre_roll.clear()

                            if (
                                self._barge_in_enabled
                                and speaking
                                and self._on_barge_in is not None
                            ):
                                loop.call_soon_threadsafe(self._on_barge_in)
                    else:
                        speech_streak = 0
                else:
                    voiced_frames.append(frame)
                    if is_speech:
                        silence_streak = 0
                    else:
                        silence_streak += 1

                    if (
                        silence_streak >= silence_limit
                        or len(voiced_frames) >= max_utterance_frames
                    ):
                        if len(voiced_frames) < min_utterance_frames:
                            voiced_frames.clear()
                            in_speech = False
                            speech_streak = 0
                            silence_streak = 0
                            continue
                        pcm_bytes = b"".join(voiced_frames)
                        voiced_frames.clear()
                        return pcm_bytes
