"""Main entry point and async conversation loop for Capri (`python -m src.main`)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import sys
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import aiohttp

from src.config import Config
from src.llm import AssistantClient, InputSource, OutputSink


class ConsoleInput:
    """Non-blocking console input via `asyncio.to_thread`."""

    def __init__(self, prompt: str = "\nYou: ") -> None:
        self._prompt = prompt

    async def get_input(self) -> str | None:
        try:
            return await asyncio.to_thread(input, self._prompt)
        except EOFError:
            return None


class ConsoleStreamingOutput:
    """Streams tokens directly to stdout."""

    def __init__(self, prefix: str = "Assistant: ") -> None:
        self._prefix = prefix

    async def on_start(self) -> None:
        print(self._prefix, end="", flush=True)

    async def on_token(self, token: str) -> None:
        print(token, end="", flush=True)

    async def on_finish(self, full_text: str) -> None:
        print(flush=True)

    async def on_error(self, message: str) -> None:
        print(f"\n[Error] {message}", file=sys.stderr, flush=True)

    async def on_info(self, message: str) -> None:
        print(f"[Info] {message}", flush=True)


async def run_assistant(
    config: Config,
    input_source: InputSource,
    output_sink: OutputSink,
) -> None:
    """Main asynchronous conversation loop."""
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=15)
    connector = aiohttp.TCPConnector(limit=4)

    async with aiohttp.ClientSession(
        timeout=timeout, connector=connector, trust_env=True
    ) as session:
        client = AssistantClient(config=config, session=session, output=output_sink)
        await output_sink.on_info(
            f"Ready ({config.llm_model}). Commands: /clear, /exit"
        )
        active_task: asyncio.Task[str | None] | None = None

        async def _cancel_active() -> None:
            nonlocal active_task
            if active_task is not None and not active_task.done():
                if hasattr(output_sink, "interrupt"):
                    output_sink.interrupt()
                active_task.cancel()
                try:
                    await active_task
                except asyncio.CancelledError:
                    pass
            active_task = None

        try:
            while True:
                raw = await input_source.get_input()
                if raw is None:
                    break

                # Strict check: skip empty or whitespace-only STT/console results
                text = raw.strip() if isinstance(raw, str) else ""
                if not text:
                    continue

                cmd = text.lower()
                if cmd == "/exit":
                    break
                if cmd == "/clear":
                    await _cancel_active()
                    client.clear_history()
                    await output_sink.on_info("Conversation history cleared.")
                    continue

                await _cancel_active()
                active_task = asyncio.create_task(
                    client.send_message(text), name="send-message"
                )
        finally:
            await _cancel_active()


def _configure_windows_stdio() -> None:
    """Ensure valid UTF-8 stdio streams on Windows, including under pythonw.exe."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    else:
        reconfigure = getattr(sys.stdout, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")

    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    else:
        reconfigure = getattr(sys.stderr, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def _build_io(config: Config, force_text: bool) -> tuple[InputSource, OutputSink]:
    """Instantiate voice I/O or fall back cleanly to console text mode."""
    if not force_text and config.voice_mode:
        try:
            from src.audio_io import MicrophoneVADCapture
            from src.stt import STTTranscriber, VoiceInputSource
            from src.tts import VoiceOutputSink, create_tts_provider

            output_sink = VoiceOutputSink(
                provider=create_tts_provider(config),
                voice=config.tts_voice,
                output_device=config.audio_output_device,
            )
            capture = MicrophoneVADCapture(
                min_rms=config.vad_min_rms,
                barge_in_enabled=config.barge_in_enabled,
                mic_device=config.mic_device,
                is_speaking_fn=lambda: output_sink.is_speaking,
                on_barge_in=output_sink.interrupt,
            )
            transcriber = STTTranscriber(
                stt_mode=config.stt_mode,
                stt_model=config.stt_model,
                stt_endpoint_url=config.stt_endpoint_url,
                stt_api_key=config.resolved_stt_api_key,
                proxy_url=config.proxy_url,
                whisper_model=config.whisper_model,
                wake_words=config.wake_words,
            )
            return VoiceInputSource(capture=capture, transcriber=transcriber), output_sink
        except Exception as exc:
            print(
                f"[Warning] Voice I/O unavailable ({exc}); falling back to console mode.",
                file=sys.stderr,
                flush=True,
            )

    return ConsoleInput(), ConsoleStreamingOutput()


def main(argv: list[str] | None = None) -> int:
    _configure_windows_stdio()
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Capri lightweight desktop voice assistant")
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run in terminal/CLI mode instead of launching the desktop GUI.",
    )
    parser.add_argument(
        "--text",
        action="store_true",
        help="Force console text mode (implies --cli).",
    )
    args = parser.parse_args(argv)

    try:
        config = Config.from_env()
    except ValueError as exc:
        print(f"[Config Error] {exc}", file=sys.stderr)
        return 1

    if not args.cli and not args.text:
        try:
            from gui import CapriApp

            app = CapriApp(config)
            app.start_backend(
                lambda: run_assistant(config, app.input_source, app.output_sink)
            )

            def _handle_sigint(_sig: int, _frame: Any) -> None:
                try:
                    app.after(0, app.quit_cleanly)
                except Exception:
                    pass

            prev_sigint = signal.signal(signal.SIGINT, _handle_sigint)
            try:
                app.mainloop()
            except KeyboardInterrupt:
                app.quit_cleanly()
            finally:
                signal.signal(signal.SIGINT, prev_sigint)
            return 0
        except Exception as exc:
            print(
                f"[Warning] Desktop GUI unavailable ({exc}); falling back to CLI mode.",
                file=sys.stderr,
                flush=True,
            )

    input_source, output_sink = _build_io(config, force_text=args.text)

    try:
        asyncio.run(run_assistant(config, input_source, output_sink))
    except KeyboardInterrupt:
        if hasattr(output_sink, "interrupt"):
            output_sink.interrupt()
        print("\n[Info] Exiting.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
