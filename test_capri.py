"""Fast, offline unit test suite for modular Capri (`src/` and `gui.py`)."""

from __future__ import annotations

import asyncio
import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch


def _install_optional_stubs() -> None:
    """Provide lightweight stubs when audio/UI packages are absent in minimal .venv."""
    for name in (
        "edge_tts",
        "faster_whisper",
        "numpy",
        "sounddevice",
        "soundfile",
        "webrtcvad",
        "customtkinter",
        "pystray",
        "PIL",
        "PIL.Image",
        "PIL.ImageDraw",
    ):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)

    fw = sys.modules["faster_whisper"]
    if not hasattr(fw, "WhisperModel"):
        fw.WhisperModel = MagicMock

    sd = sys.modules["sounddevice"]
    if not hasattr(sd, "stop"):
        sd.stop = MagicMock()
    if not hasattr(sd, "play"):
        sd.play = MagicMock()
    if not hasattr(sd, "wait"):
        sd.wait = MagicMock()
    if not hasattr(sd, "RawInputStream"):
        sd.RawInputStream = MagicMock
    if not hasattr(sd, "query_devices"):
        sd.query_devices = MagicMock(return_value=[])

    sf = sys.modules["soundfile"]
    if not hasattr(sf, "read"):
        sf.read = MagicMock(return_value=([], 24000))

    wv = sys.modules["webrtcvad"]
    if not hasattr(wv, "Vad"):
        wv.Vad = MagicMock

    np_mod = sys.modules["numpy"]
    if not hasattr(np_mod, "int16"):
        np_mod.int16 = "int16"
    if not hasattr(np_mod, "float32"):
        np_mod.float32 = "float32"
    if not hasattr(np_mod, "frombuffer"):
        class _FakeArray:
            def __init__(self, n: int = 480) -> None:
                self._n = n

            def astype(self, _dtype):
                return self

            def tobytes(self) -> bytes:
                return b"\x00\x00" * self._n

            def __len__(self) -> int:
                return self._n

            def __truediv__(self, _other):
                return self

            def __mul__(self, _other):
                return self

            def __pow__(self, _other):
                return self

        np_mod.frombuffer = lambda buf, dtype=None: _FakeArray(len(buf) // 2)
        np_mod.mean = lambda arr: 1_000_000.0
        np_mod.sqrt = lambda val: val ** 0.5
        np_mod.abs = lambda arr: arr
        np_mod.max = lambda arr: 1000
        np_mod.clip = lambda arr, _lo, _hi: arr

    ctk = sys.modules["customtkinter"]
    if not hasattr(ctk, "CTk"):
        ctk.CTk = object

    pil = sys.modules["PIL"]
    pil.Image = sys.modules["PIL.Image"]
    pil.ImageDraw = sys.modules["PIL.ImageDraw"]


_install_optional_stubs()

import gui  # noqa: E402
from src import audio_io, config as cfg_mod, llm, main as main_mod, stt, tts  # noqa: E402


class _FakeStreamContent:
    def __init__(self, lines: list[bytes], raw_body: bytes = b"") -> None:
        self._lines = lines
        self._raw_body = raw_body

    def __aiter__(self):
        return self._iter_lines()

    async def _iter_lines(self):
        for line in self._lines:
            await asyncio.sleep(0)
            yield line

    async def read(self, _n: int = -1) -> bytes:
        return self._raw_body


class _FakeResponse:
    def __init__(
        self,
        status: int = 200,
        lines: list[bytes] | None = None,
        raw_body: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        self.headers = headers or {}
        self.content = _FakeStreamContent(lines or [], raw_body=raw_body)

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


class _RecordingOutputSink:
    def __init__(self) -> None:
        self.started = 0
        self.tokens: list[str] = []
        self.finished: list[str] = []
        self.errors: list[str] = []
        self.infos: list[str] = []

    async def on_start(self) -> None:
        self.started += 1

    async def on_token(self, token: str) -> None:
        self.tokens.append(token)

    async def on_finish(self, full_text: str) -> None:
        self.finished.append(full_text)

    async def on_error(self, message: str) -> None:
        self.errors.append(message)

    async def on_info(self, message: str) -> None:
        self.infos.append(message)


class TestConfigParsing(unittest.TestCase):
    @patch("src.config.load_dotenv")
    def test_missing_api_key_raises(self, _mock_dotenv) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                cfg_mod.Config.from_env()

    @patch("src.config.load_dotenv")
    def test_defaults_and_12_message_cap(self, _mock_dotenv) -> None:
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "secret", "MAX_HISTORY_MESSAGES": "50"},
            clear=True,
        ):
            cfg = cfg_mod.Config.from_env()

        self.assertEqual(cfg.stt_mode, "groq")
        self.assertEqual(cfg.stt_model, "whisper-large-v3-turbo")
        self.assertEqual(
            cfg.stt_endpoint_url, "https://api.groq.com/openai/v1/audio/transcriptions"
        )
        self.assertEqual(
            cfg.endpoint_url, "https://api.mistral.ai/v1/chat/completions"
        )
        self.assertEqual(cfg.llm_model, "mistral-small-latest")
        self.assertEqual(cfg.tts_model, "gemini-3.8-flash-lite-tts")
        self.assertEqual(cfg.max_history_messages, 12)

    @patch("src.config.load_dotenv")
    def test_llm_api_key_alias_takes_precedence(self, _mock_dotenv) -> None:
        with patch.dict(
            os.environ,
            {"LLM_API_KEY": "mistral-key", "GEMINI_API_KEY": "legacy-key"},
            clear=True,
        ):
            cfg = cfg_mod.Config.from_env()
            self.assertEqual(cfg.api_key, "mistral-key")

    @patch("src.config.load_dotenv")
    def test_stt_mode_aliases_normalize_to_groq(self, _mock_dotenv) -> None:
        for alias in ("groq", "openai_whisper", "cloud"):
            with patch.dict(
                os.environ,
                {"GEMINI_API_KEY": "secret", "STT_MODE": alias},
                clear=True,
            ):
                cfg = cfg_mod.Config.from_env()
                self.assertEqual(cfg.stt_mode, "groq")


class TestLLMStreaming(unittest.IsolatedAsyncioTestCase):
    def _make_config(self, max_history: int = 12) -> cfg_mod.Config:
        return cfg_mod.Config(
            api_key="test-key",
            llm_model="gemini-3.8-flash",
            system_prompt="Be concise.",
            max_history_messages=max_history,
        )

    async def test_sse_streaming_and_12_msg_history_cap(self) -> None:
        lines = [
            b": keepalive\n",
            b"data: {malformed_json\n",
            b'data: {"choices":[{"delta":{"content":"OK"}}]}\n',
            b"data: [DONE]\n",
        ]
        session = MagicMock()
        session.post.side_effect = lambda *_a, **_kw: _FakeResponse(status=200, lines=lines)

        out = _RecordingOutputSink()
        client = llm.AssistantClient(self._make_config(max_history=20), session, out)
        for i in range(8):
            reply = await client.send_message(f"msg {i}")
            self.assertEqual(reply, "OK")

        # 8 turns * 2 = 16 messages, strictly capped at 12
        self.assertEqual(len(client._history), 12)

    async def test_api_error_returns_none_without_crashing(self) -> None:
        out = _RecordingOutputSink()
        session = MagicMock()
        session.post.return_value = _FakeResponse(status=500, raw_body=b"Server error")

        client = llm.AssistantClient(self._make_config(), session, out)
        res = await client.send_message("hi")
        self.assertIsNone(res)
        self.assertEqual(len(client._history), 0)
        self.assertIn("HTTP 500", out.errors[0])

    async def test_mistral_routing_and_large_fallback(self) -> None:
        cfg = cfg_mod.Config(
            api_key="mistral-key",
            api_base_url="https://api.mistral.ai/v1",
            llm_model="mistral-small-latest",
            fallback_model="mistral-large-latest",
            system_prompt="Be concise.",
            max_history_messages=12,
        )
        posted: list[tuple[str, dict]] = []

        def _fake_post(url, **kwargs):
            posted.append((url, kwargs.get("json", {})))
            if len(posted) <= 3:
                return _FakeResponse(status=429, raw_body=b"Rate limit")
            return _FakeResponse(
                status=200,
                lines=[
                    b'data: {"choices":[{"delta":{"content":"Mistral OK"}}]}\n',
                    b"data: [DONE]\n",
                ],
            )

        session = MagicMock()
        session.post.side_effect = _fake_post
        out = _RecordingOutputSink()
        client = llm.AssistantClient(cfg, session, out)

        with patch("src.llm.asyncio.sleep", return_value=None):
            reply = await client.send_message("Привет")

        self.assertEqual(reply, "Mistral OK")
        self.assertEqual(posted[0][0], "https://api.mistral.ai/v1/chat/completions")
        self.assertEqual(posted[0][1]["model"], "mistral-small-latest")
        self.assertEqual(set(posted[0][1].keys()), {"model", "messages", "stream"})
        self.assertEqual(posted[-1][1]["model"], "mistral-large-latest")

    async def test_run_assistant_skips_empty_stt_results(self) -> None:
        class _SeqInput:
            def __init__(self) -> None:
                self._items = iter(["", "   ", "hello", "/exit"])

            async def get_input(self) -> str | None:
                await asyncio.sleep(0)
                return next(self._items, None)

        seen: list[str] = []

        async def _fake_send(self_client, text: str) -> str:
            seen.append(text)
            return "ok"

        with patch.object(llm.AssistantClient, "send_message", _fake_send):
            await main_mod.run_assistant(self._make_config(), _SeqInput(), _RecordingOutputSink())

        self.assertEqual(seen, ["hello"])

    async def test_mistral_routing_and_large_fallback(self) -> None:
        cfg = cfg_mod.Config(
            api_key="mistral-secret",
            api_base_url="https://api.mistral.ai/v1",
            llm_model="mistral-small-latest",
            fallback_model="mistral-large-latest",
            system_prompt="Be concise.",
            max_history_messages=12,
        )
        out = _RecordingOutputSink()
        calls: list[tuple[str, dict]] = []

        def _fake_post(url, **kwargs):
            calls.append((url, kwargs.get("json", {})))
            if len(calls) <= 3:
                return _FakeResponse(status=429, raw_body=b"Rate limited")
            return _FakeResponse(
                status=200,
                lines=[
                    b'data: {"choices":[{"delta":{"content":"Mistral OK"}}]}\n',
                    b"data: [DONE]\n",
                ],
            )

        session = MagicMock()
        session.post.side_effect = _fake_post
        client = llm.AssistantClient(cfg, session, out)
        with patch("src.llm.asyncio.sleep", return_value=None):
            reply = await client.send_message("ping")

        self.assertEqual(reply, "Mistral OK")
        self.assertEqual(len(calls), 4)
        self.assertTrue(
            all(url == "https://api.mistral.ai/v1/chat/completions" for url, _ in calls)
        )
        self.assertEqual(calls[0][1]["model"], "mistral-small-latest")
        self.assertEqual(calls[3][1]["model"], "mistral-large-latest")
        self.assertEqual(set(calls[0][1].keys()), {"model", "messages", "stream"})


class TestTTSAndSTTResilience(unittest.IsolatedAsyncioTestCase):
    async def test_tts_skips_empty_or_whitespace_text(self) -> None:
        sink = tts.VoiceOutputSink()
        with patch.object(tts.edge_provider.edge_tts, "Communicate", create=True) as mock_comm:
            self.assertIsNone(await sink.synthesize_text(""))
            self.assertIsNone(await sink.synthesize_text("   \n\t "))
            self.assertIsNone(await sink.synthesize_text("***   ###"))
            mock_comm.assert_not_called()

    async def test_tts_factory_and_edge_fallback(self) -> None:
        cfg_fish = cfg_mod.Config(
            api_key="k",
            tts_provider="fish",
            fish_api_key="fk",
            fish_voice_id="vid",
            fish_model="speech-1.6",
            tts_voice="ru-RU-DmitryNeural",
        )
        provider = tts.create_tts_provider(cfg_fish)
        self.assertIsInstance(provider, tts.FallbackTTS)

        # Empty input returns None without calling primary or fallback
        self.assertIsNone(await provider.synthesize("   "))

        # Primary failure automatically falls back to EdgeTTSProvider
        with (
            patch.object(provider._primary, "synthesize", return_value=None) as mock_primary,
            patch.object(provider._fallback, "synthesize", return_value=b"EDGE_AUDIO") as mock_edge,
        ):
            audio = await provider.synthesize("Привет")
            self.assertEqual(audio, b"EDGE_AUDIO")
            mock_primary.assert_called_once()
            mock_edge.assert_called_once()

        cfg_gem = cfg_mod.Config(api_key="k", tts_provider="gemini", tts_model="gemini-3.8-flash-lite-tts")
        gem_provider = tts.create_tts_provider(cfg_gem)
        self.assertIsInstance(gem_provider, tts.FallbackTTS)
        self.assertIsInstance(gem_provider._primary, tts.GeminiTTSProvider)

    async def test_groq_stt_multipart_transcriptions(self) -> None:
        captured: dict[str, object] = {}

        class _OkResp:
            status = 200

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def json(self):
                return {"text": "Капри, открой консоль"}

        class _FakeSession:
            def __init__(self, **_kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def post(self, url, **kwargs):
                captured["url"] = url
                captured["data"] = kwargs.get("data")
                return _OkResp()

        transcriber = stt.STTTranscriber(
            stt_mode="groq",
            stt_model="whisper-large-v3-turbo",
            stt_endpoint_url="https://api.groq.com/openai/v1/audio/transcriptions",
            stt_api_key="gsk-test",
            wake_words=("капри",),
        )
        with patch.object(stt.aiohttp, "ClientSession", _FakeSession):
            res = await transcriber.transcribe(b"\x10\x00" * 480)

        self.assertEqual(res, "открой консоль")
        self.assertEqual(
            captured["url"], "https://api.groq.com/openai/v1/audio/transcriptions"
        )
        form = captured["data"]
        self.assertIsInstance(form, stt.aiohttp.FormData)
        field_names = [f[0]["name"] for f in form._fields]
        self.assertIn("file", field_names)
        self.assertIn("model", field_names)
        self.assertIn("language", field_names)
        field_values = {f[0]["name"]: f[2] for f in form._fields}
        self.assertEqual(field_values["model"], "whisper-large-v3-turbo")
        self.assertEqual(field_values["language"], "ru")

    async def test_stt_api_error_returns_none(self) -> None:
        class _ErrResp:
            status = 503

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            @property
            def content(self):
                return _FakeStreamContent([], raw_body=b"Service Unavailable")

        class _FakeSession:
            def __init__(self, **_kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def post(self, *_a, **_kw):
                return _ErrResp()

        transcriber = stt.STTTranscriber(
            stt_mode="gemini_audio",
            stt_endpoint_url="https://example.com/v1/chat/completions",
            stt_api_key="k",
        )
        with patch.object(stt.aiohttp, "ClientSession", _FakeSession):
            res = await transcriber.transcribe(b"\x10\x00" * 480)
        self.assertIsNone(res)

    async def test_vad_capture_and_wake_filter(self) -> None:
        frame = b"\x01\x00" * 480
        vad_results = [False] * 2 + [True] * 16 + [False] * 30

        class _FakeStream:
            def __init__(self, **_kwargs) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args) -> bool:
                return False

            def read(self, _n: int):
                return frame, False

        fake_vad = MagicMock()
        fake_vad.is_speech.side_effect = vad_results

        with (
            patch.object(audio_io.webrtcvad, "Vad", return_value=fake_vad),
            patch.object(audio_io.sd, "RawInputStream", _FakeStream),
            patch.object(audio_io.sd, "query_devices", return_value={"default_samplerate": 16000}),
        ):
            cap = audio_io.MicrophoneVADCapture()
            pcm = cap.capture_utterance_sync(asyncio.get_running_loop())
        self.assertIsNotNone(pcm)
        self.assertGreater(len(pcm), 0)

        self.assertTrue(stt.is_hallucination("СПОКОЙНАЯ МУЗЫКА"))
        self.assertEqual(stt.extract_wake_command("Капри, который час?", ("капри",)), "который час?")

    def test_gui_quit_cleanly_is_idempotent(self) -> None:
        app = object.__new__(gui.CapriApp)
        app._closing = False
        app._hotkey_stop = MagicMock()
        app._voice_input = MagicMock()
        app._loop = None
        app._tray_icon = MagicMock()
        app.input_source = MagicMock()
        app.destroy = MagicMock()

        app.quit_cleanly()
        app.quit_cleanly()
        self.assertTrue(app._closing)
        app.destroy.assert_called_once()


if __name__ == "__main__":
    unittest.main()
