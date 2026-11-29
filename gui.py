"""Sleek, low-RAM Windows desktop UI for Capri using customtkinter and pystray."""

from __future__ import annotations

import asyncio
import ctypes
from ctypes import wintypes
import queue
import sys
import threading
from typing import TYPE_CHECKING, Callable

import customtkinter as ctk
from PIL import Image, ImageDraw
import pystray

if TYPE_CHECKING:
    from src.config import Config
    from src.llm import OutputSink

# Color palette
BG_MAIN = "#121214"
BG_CARD = "#1E1E22"
BG_USER_BUBBLE = "#23263A"
BG_INPUT = "#2B2B30"
ACCENT_PRIMARY = "#6366F1"
ACCENT_CYAN = "#38BDF8"
TEXT_PRIMARY = "#F4F4F5"
TEXT_MUTED = "#A1A1AA"
BORDER_SUBTLE = "#2E2E34"

STATUS_STYLES: dict[str, tuple[str, str]] = {
    "Idle": ("#64748B", "Idle"),
    "Listening...": ("#10B981", "Listening..."),
    "Thinking...": ("#F59E0B", "Thinking..."),
    "Speaking...": ("#6366F1", "Speaking..."),
}


def _create_tray_image() -> Image.Image:
    """Generate a compact 64x64 tray icon in memory without external assets."""
    img = Image.new("RGBA", (64, 64), (18, 18, 20, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse((4, 4, 60, 60), fill=(99, 102, 241, 255))
    draw.ellipse((18, 18, 46, 46), fill=(56, 189, 248, 255))
    draw.ellipse((26, 26, 38, 38), fill=(255, 255, 255, 255))
    return img


class GUIInputSource:
    """Bridges GUI text box, quick actions, and optional microphone STT to `InputSource`."""

    def __init__(self, gui: CapriApp) -> None:
        self._gui = gui
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def submit_text(self, text: str) -> None:
        """Thread-safe submission from the Tkinter thread."""
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._queue.put_nowait, text)

    def shutdown(self) -> None:
        """Thread-safe shutdown signal."""
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._queue.put_nowait, None)

    async def get_input(self) -> str | None:
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        return await self._queue.get()


class GUIOutputSink:
    """Streams LLM tokens into the active GUI chat bubble and optional TTS sink."""

    def __init__(
        self,
        gui: CapriApp,
        tts_sink: OutputSink | None = None,
    ) -> None:
        self._gui = gui
        self._tts_sink = tts_sink
        self._chunks: list[str] = []
        self._interrupted = False
        self._cancel_callback: Callable[[], None] | None = None

    def bind_cancel_callback(self, callback: Callable[[], None]) -> None:
        """Register callback to cancel the active HTTP completion stream."""
        self._cancel_callback = callback

    @property
    def is_speaking(self) -> bool:
        return bool(self._tts_sink is not None and getattr(self._tts_sink, "is_speaking", False))

    def interrupt(self) -> None:
        self._interrupted = True
        if self._cancel_callback is not None:
            self._cancel_callback()
        if self._tts_sink is not None and hasattr(self._tts_sink, "interrupt"):
            self._tts_sink.interrupt()
        self._gui.schedule_status("Listening..." if self._gui.mic_active else "Idle")

    async def on_start(self) -> None:
        self._interrupted = False
        self._chunks.clear()
        self._gui.schedule_status("Speaking..." if self._tts_sink else "Thinking...")
        self._gui.schedule_start_assistant_bubble()
        if self._tts_sink is not None and not self._gui.mic_muted:
            await self._tts_sink.on_start()

    async def on_token(self, token: str) -> None:
        if self._interrupted:
            return
        self._chunks.append(token)
        self._gui.enqueue_token(token)
        if self._tts_sink is not None and not self._gui.mic_muted:
            await self._tts_sink.on_token(token)

    async def on_finish(self, full_text: str) -> None:
        if self._tts_sink is not None and not self._gui.mic_muted:
            await self._tts_sink.on_finish(full_text)
        self._gui.schedule_finish_assistant_bubble()
        self._gui.schedule_status("Listening..." if self._gui.mic_active else "Idle")

    async def on_error(self, message: str) -> None:
        if self._tts_sink is not None:
            await self._tts_sink.on_error(message)
        self._gui.schedule_system_message(f"Error: {message}", is_error=True)
        self._gui.schedule_status("Listening..." if self._gui.mic_active else "Idle")

    async def on_info(self, message: str) -> None:
        self._gui.schedule_system_message(message, is_error=False)


class CapriApp(ctk.CTk):
    """Compact dark-mode desktop window for Capri with system tray and global hotkey."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        self._config = config
        self._loop: asyncio.AbstractEventLoop | None = None
        self._worker_thread: threading.Thread | None = None
        self._tray_icon: pystray.Icon | None = None
        self._hotkey_thread: threading.Thread | None = None
        self._hotkey_stop = threading.Event()

        self._token_queue: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._active_bubble_label: ctk.CTkLabel | None = None
        self._active_bubble_text: list[str] = []
        self._pulse_step = 0
        self._current_status = "Idle"
        self._latest_audio_level = 0.0
        self._closing = False
        self._pinned = False
        self.mic_muted = not config.voice_mode
        self.mic_active = config.voice_mode

        self._tts_sink: OutputSink | None = None
        self._list_output_devices = None
        if config.voice_mode:
            try:
                from src.audio_io import list_output_devices
                from src.tts import VoiceOutputSink, create_tts_provider

                self._list_output_devices = list_output_devices
                self._tts_sink = VoiceOutputSink(
                    provider=create_tts_provider(config),
                    voice=config.tts_voice,
                    output_device=config.audio_output_device,
                )
            except Exception as exc:
                self.mic_muted = True
                self.mic_active = False
                self.after(
                    200,
                    lambda m=f"Voice I/O unavailable ({exc}). Text mode active.": self._add_system_message(
                        m, is_error=False
                    ),
                )

        self.input_source = GUIInputSource(self)
        self.output_sink = GUIOutputSink(self, tts_sink=self._tts_sink)

        self._voice_input = None
        if config.voice_mode and self._tts_sink is not None:
            try:
                from src.audio_io import MicrophoneVADCapture, list_input_devices
                from src.stt import STTTranscriber, VoiceInputSource

                self._list_input_devices = list_input_devices
                capture = MicrophoneVADCapture(
                    min_rms=config.vad_min_rms,
                    barge_in_enabled=config.barge_in_enabled,
                    mic_device=config.mic_device,
                    on_audio_level=self._set_audio_level,
                    is_speaking_fn=lambda: self.output_sink.is_speaking,
                    on_barge_in=self.output_sink.interrupt,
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
                self._voice_input = VoiceInputSource(capture=capture, transcriber=transcriber)
                self._voice_input.set_muted(self.mic_muted)
            except Exception as exc:
                self.mic_muted = True
                self.mic_active = False
                self.after(
                    200,
                    lambda m=f"Microphone unavailable ({exc}). Text mode active.": self._add_system_message(
                        m, is_error=False
                    ),
                )

        self._setup_window()
        self._build_ui()
        self._setup_tray()
        self._start_hotkey_listener()

        self.after(30, self._poll_ui_queues)
        self.after(120, self._animate_status_orb)

    def _build_device_selector(
        self,
        parent: ctk.CTkFrame,
        row: int,
        pady: tuple[int, int],
        default_label: str,
        devices: list[tuple[int, str]],
        command: Callable[[str], None],
    ) -> tuple[dict[str, int], ctk.CTkOptionMenu]:
        """Build a compact audio device dropdown and index mapping."""
        device_map: dict[str, int] = {}
        labels = [default_label]
        for idx, name in devices:
            short = name if len(name) <= 32 else f"{name[:29]}..."
            label = f"{idx}: {short}"
            device_map[label] = idx
            labels.append(label)

        menu = ctk.CTkOptionMenu(
            parent,
            values=labels,
            height=24,
            font=ctk.CTkFont(size=11),
            fg_color=BG_INPUT,
            button_color=BG_INPUT,
            button_hover_color="#3A3A42",
            text_color=TEXT_MUTED,
            command=command,
        )
        menu.grid(row=row, column=0, columnspan=3, padx=12, pady=pady, sticky="ew")
        return device_map, menu

    def _setup_window(self) -> None:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")
        self.title("Capri")
        self.geometry("440x680")
        self.minsize(360, 520)
        self.configure(fg_color=BG_MAIN)
        self.protocol("WM_DELETE_WINDOW", self._minimize_to_tray)

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Header Bar
        header = ctk.CTkFrame(
            self, fg_color=BG_CARD, corner_radius=12, border_width=1, border_color=BORDER_SUBTLE
        )
        header.grid(row=0, column=0, padx=12, pady=(12, 6), sticky="ew")
        header.grid_columnconfigure(1, weight=1)

        title_frame = ctk.CTkFrame(header, fg_color="transparent")
        title_frame.grid(row=0, column=0, padx=12, pady=10, sticky="w")

        ctk.CTkLabel(
            title_frame,
            text="Capri",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=TEXT_PRIMARY,
        ).pack(side="left")

        ctk.CTkLabel(
            title_frame,
            text=f" {self._config.llm_model} ",
            font=ctk.CTkFont(size=11),
            fg_color=BG_INPUT,
            text_color=ACCENT_CYAN,
            corner_radius=6,
        ).pack(side="left", padx=(8, 0))

        # Status Pill + Mic Level
        status_frame = ctk.CTkFrame(header, fg_color="transparent")
        status_frame.grid(row=0, column=1, padx=6, pady=10, sticky="e")

        self._orb_label = ctk.CTkLabel(
            status_frame, text="●", font=ctk.CTkFont(size=14), text_color="#64748B"
        )
        self._orb_label.pack(side="left", padx=(0, 4))

        self._status_label = ctk.CTkLabel(
            status_frame,
            text="Idle",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=TEXT_MUTED,
        )
        self._status_label.pack(side="left")

        self._level_bar = ctk.CTkProgressBar(
            header, height=3, progress_color=ACCENT_CYAN, fg_color=BG_INPUT
        )
        self._level_bar.grid(row=1, column=0, columnspan=3, padx=12, pady=(0, 6), sticky="ew")
        self._level_bar.set(0.0)

        # Audio Device Selectors
        mic_devices = self._list_input_devices() if self._voice_input is not None else []
        self._mic_device_map, self._mic_menu = self._build_device_selector(
            header, row=2, pady=(0, 4), default_label="Default Mic",
            devices=mic_devices, command=self._on_mic_device_selected,
        )
        speaker_devices = self._list_output_devices() if self._list_output_devices is not None else []
        self._speaker_device_map, self._speaker_menu = self._build_device_selector(
            header, row=3, pady=(0, 8), default_label="Default Speaker",
            devices=speaker_devices, command=self._on_output_device_selected,
        )

        # Header quick actions
        actions = ctk.CTkFrame(header, fg_color="transparent")
        actions.grid(row=0, column=2, padx=(4, 10), pady=8, sticky="e")

        self._pin_btn = ctk.CTkButton(
            actions,
            text="📌",
            width=28,
            height=28,
            corner_radius=8,
            fg_color=BG_INPUT,
            hover_color="#3A3A42",
            command=self._toggle_pin,
        )
        self._pin_btn.pack(side="left", padx=2)

        ctk.CTkButton(
            actions,
            text="🗑",
            width=28,
            height=28,
            corner_radius=8,
            fg_color=BG_INPUT,
            hover_color="#3A3A42",
            command=self._clear_chat,
        ).pack(side="left", padx=2)

        ctk.CTkButton(
            actions,
            text="—",
            width=28,
            height=28,
            corner_radius=8,
            fg_color=BG_INPUT,
            hover_color="#3A3A42",
            command=self._minimize_to_tray,
        ).pack(side="left", padx=2)

        # Scrollable Chat Feed
        self._chat_frame = ctk.CTkScrollableFrame(
            self, fg_color=BG_MAIN, corner_radius=0, scrollbar_button_color=BG_INPUT
        )
        self._chat_frame.grid(row=1, column=0, padx=10, pady=4, sticky="nsew")
        self._chat_frame.grid_columnconfigure(0, weight=1)

        # Bottom Control Bar
        controls = ctk.CTkFrame(
            self, fg_color=BG_CARD, corner_radius=12, border_width=1, border_color=BORDER_SUBTLE
        )
        controls.grid(row=2, column=0, padx=12, pady=(6, 12), sticky="ew")
        controls.grid_columnconfigure(0, weight=1)

        self._textbox = ctk.CTkTextbox(
            controls,
            height=44,
            fg_color=BG_INPUT,
            text_color=TEXT_PRIMARY,
            corner_radius=10,
            border_width=0,
            wrap="word",
            font=ctk.CTkFont(size=13),
        )
        self._textbox.grid(row=0, column=0, padx=(10, 6), pady=10, sticky="ew")
        self._textbox.bind("<Return>", self._on_enter_key)
        self._textbox.bind("<Shift-Return>", lambda _e: None)

        btn_box = ctk.CTkFrame(controls, fg_color="transparent")
        btn_box.grid(row=0, column=1, padx=(0, 10), pady=10, sticky="e")

        self._mic_btn = ctk.CTkButton(
            btn_box,
            text="🎙" if not self.mic_muted else "🔇",
            width=36,
            height=36,
            corner_radius=10,
            fg_color=ACCENT_PRIMARY if not self.mic_muted else BG_INPUT,
            hover_color="#4F46E5" if not self.mic_muted else "#3A3A42",
            command=self._toggle_mic,
        )
        self._mic_btn.pack(side="left", padx=3)

        self._stop_btn = ctk.CTkButton(
            btn_box,
            text="⏹",
            width=36,
            height=36,
            corner_radius=10,
            fg_color="#3F2428",
            hover_color="#DC2626",
            text_color="#FCA5A5",
            command=self._stop_barge_in,
        )
        self._stop_btn.pack(side="left", padx=3)

        self._wake_active = bool(self._config.wake_words)
        self._wake_btn = ctk.CTkButton(
            btn_box,
            text="Wake Word" if self._wake_active else "Open Mic",
            width=78,
            height=36,
            corner_radius=10,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=ACCENT_PRIMARY if self._wake_active else BG_INPUT,
            hover_color="#4F46E5" if self._wake_active else "#3A3A42",
            command=self._toggle_wake_filter,
        )
        self._wake_btn.pack(side="left", padx=3)

    # --- Thread-safe UI scheduling ---
    def schedule_status(self, status: str) -> None:
        self.after(0, lambda s=status: self._set_status(s))

    def _set_audio_level(self, level: float) -> None:
        self._latest_audio_level = level

    def schedule_start_assistant_bubble(self) -> None:
        self.after(0, self._start_assistant_bubble)

    def schedule_finish_assistant_bubble(self) -> None:
        self.after(0, self._finish_assistant_bubble)

    def schedule_system_message(self, text: str, is_error: bool = False) -> None:
        self.after(0, lambda t=text, e=is_error: self._add_system_message(t, e))

    def enqueue_token(self, token: str) -> None:
        self._token_queue.put(token)

    def _set_status(self, status: str) -> None:
        self._current_status = status
        color, label = STATUS_STYLES.get(status, ("#64748B", status))
        self._orb_label.configure(text_color=color)
        self._status_label.configure(text=label, text_color=TEXT_PRIMARY if status != "Idle" else TEXT_MUTED)
        if status != "Listening...":
            self._level_bar.set(0.0)

    def _animate_status_orb(self) -> None:
        if self._closing:
            return
        self._pulse_step = (self._pulse_step + 1) % 6
        if self._current_status in ("Listening...", "Thinking...", "Speaking..."):
            glyph = "◉" if self._pulse_step < 3 else "●"
            self._orb_label.configure(text=glyph)
        else:
            self._orb_label.configure(text="●")
        self.after(220, self._animate_status_orb)

    def _is_near_bottom(self) -> bool:
        try:
            _, bottom = self._chat_frame._parent_canvas.yview()
            return bottom >= 0.96
        except Exception:
            return True

    def _scroll_to_bottom(self) -> None:
        try:
            self._chat_frame._parent_canvas.yview_moveto(1.0)
        except Exception:
            pass

    def _add_bubble(self, text: str, is_user: bool) -> ctk.CTkLabel:
        should_scroll = self._is_near_bottom()
        row = len(self._chat_frame.winfo_children())
        bubble = ctk.CTkFrame(
            self._chat_frame,
            fg_color=BG_USER_BUBBLE if is_user else BG_CARD,
            corner_radius=12,
            border_width=1,
            border_color=ACCENT_PRIMARY if is_user else BORDER_SUBTLE,
        )
        bubble.grid(
            row=row,
            column=0,
            padx=(54, 6) if is_user else (6, 54),
            pady=4,
            sticky="e" if is_user else "w",
        )
        lbl = ctk.CTkLabel(
            bubble,
            text=text,
            wraplength=310,
            justify="left",
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(size=13),
        )
        lbl.pack(padx=12, pady=8)
        if should_scroll:
            self.after(10, self._scroll_to_bottom)
        return lbl

    def _add_system_message(self, text: str, is_error: bool = False) -> None:
        should_scroll = self._is_near_bottom()
        row = len(self._chat_frame.winfo_children())
        lbl = ctk.CTkLabel(
            self._chat_frame,
            text=text,
            wraplength=360,
            justify="center",
            text_color="#F87171" if is_error else TEXT_MUTED,
            font=ctk.CTkFont(size=11),
        )
        lbl.grid(row=row, column=0, padx=12, pady=4)
        if should_scroll:
            self.after(10, self._scroll_to_bottom)

    def _start_assistant_bubble(self) -> None:
        self._active_bubble_text.clear()
        self._active_bubble_label = self._add_bubble("", is_user=False)

    def _finish_assistant_bubble(self) -> None:
        self._drain_tokens()
        self._active_bubble_label = None

    def _drain_tokens(self) -> None:
        if self._active_bubble_label is None:
            while not self._token_queue.empty():
                self._token_queue.get_nowait()
            return

        updated = False
        while not self._token_queue.empty():
            self._active_bubble_text.append(self._token_queue.get_nowait())
            updated = True

        if updated:
            should_scroll = self._is_near_bottom()
            self._active_bubble_label.configure(text="".join(self._active_bubble_text))
            if should_scroll:
                self._scroll_to_bottom()

    def _poll_ui_queues(self) -> None:
        if self._closing:
            return
        self._drain_tokens()
        if self._current_status == "Listening...":
            self._level_bar.set(self._latest_audio_level)
        self.after(25, self._poll_ui_queues)

    # --- User Actions ---
    def _on_enter_key(self, event) -> str | None:
        if event.state & 0x1:  # Shift held -> newline
            return None
        text = self._textbox.get("1.0", "end").strip()
        self._textbox.delete("1.0", "end")
        if text:
            self._submit_user_text(text)
        return "break"

    def _submit_user_text(self, text: str) -> None:
        if text.lower() == "/clear":
            self._clear_chat()
            return
        if text.lower() == "/exit":
            self._quit_app()
            return
        self._add_bubble(text, is_user=True)
        self._set_status("Thinking...")
        self.input_source.submit_text(text)

    def _toggle_pin(self) -> None:
        self._pinned = not self._pinned
        self.attributes("-topmost", self._pinned)
        self._pin_btn.configure(fg_color=ACCENT_PRIMARY if self._pinned else BG_INPUT)

    def _clear_chat(self) -> None:
        for child in self._chat_frame.winfo_children():
            child.destroy()
        self._active_bubble_label = None
        self.input_source.submit_text("/clear")

    def _on_mic_device_selected(self, label: str) -> None:
        if self._voice_input is not None:
            dev_idx = self._mic_device_map.get(label)
            self._voice_input.set_mic_device(dev_idx)
            self._add_system_message(f"Switched mic: {label}", is_error=False)

    def _on_output_device_selected(self, label: str) -> None:
        if self._tts_sink is not None and hasattr(self._tts_sink, "set_output_device"):
            dev_idx = self._speaker_device_map.get(label)
            self._tts_sink.set_output_device(dev_idx)
            self._add_system_message(f"Switched speaker: {label}", is_error=False)

    def _toggle_mic(self) -> None:
        self.mic_muted = not self.mic_muted
        self.mic_active = not self.mic_muted
        if self._voice_input is not None:
            self._voice_input.set_muted(self.mic_muted)
        self._mic_btn.configure(
            text="🎙" if not self.mic_muted else "🔇",
            fg_color=ACCENT_PRIMARY if not self.mic_muted else BG_INPUT,
        )
        if self.mic_muted and self._tts_sink is not None and hasattr(self._tts_sink, "interrupt"):
            self._tts_sink.interrupt()
        self._set_status("Listening..." if self.mic_active else "Idle")

    def _stop_barge_in(self) -> None:
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self.output_sink.interrupt)

    def _toggle_wake_filter(self) -> None:
        self._wake_active = not self._wake_active
        if self._voice_input is not None:
            self._voice_input.set_wake_filter_enabled(self._wake_active)
        self._wake_btn.configure(
            text="Wake Word" if self._wake_active else "Open Mic",
            fg_color=ACCENT_PRIMARY if self._wake_active else BG_INPUT,
            hover_color="#4F46E5" if self._wake_active else "#3A3A42",
        )
        state = "Wake Word" if self._wake_active else "Open Mic"
        self._add_system_message(f"Mic mode: {state}.", is_error=False)

    # --- System Tray & Global Hotkey ---
    def _setup_tray(self) -> None:
        menu = pystray.Menu(
            pystray.MenuItem("Show Capri", lambda _icon, _item: self.after(0, self._restore_window)),
            pystray.MenuItem("Toggle Mic", lambda _icon, _item: self.after(0, self._toggle_mic)),
            pystray.MenuItem("Exit", lambda _icon, _item: self.after(0, self._quit_app)),
        )
        self._tray_icon = pystray.Icon("Capri", _create_tray_image(), "Capri Assistant", menu)
        threading.Thread(target=self._tray_icon.run, daemon=True, name="tray-thread").start()

    def _minimize_to_tray(self) -> None:
        self.withdraw()

    def _restore_window(self) -> None:
        self.deiconify()
        self.lift()
        self.focus_force()

    def _start_hotkey_listener(self) -> None:
        """Register Alt+Space global hotkey on Windows via user32.RegisterHotKey."""
        if sys.platform != "win32":
            return

        def _hotkey_loop() -> None:
            user32 = ctypes.windll.user32
            MOD_ALT = 0x0001
            MOD_NOREPEAT = 0x4000
            VK_SPACE = 0x20
            WM_HOTKEY = 0x0312
            if not user32.RegisterHotKey(None, 1, MOD_ALT | MOD_NOREPEAT, VK_SPACE):
                return
            msg = wintypes.MSG()
            try:
                while not self._hotkey_stop.is_set():
                    if user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                        if msg.message == WM_HOTKEY and msg.wParam == 1:
                            self.after(0, self._restore_window)
                    else:
                        self._hotkey_stop.wait(0.08)
            finally:
                user32.UnregisterHotKey(None, 1)

        self._hotkey_thread = threading.Thread(
            target=_hotkey_loop, daemon=True, name="hotkey-thread"
        )
        self._hotkey_thread.start()

    def quit_cleanly(self) -> None:
        """Public idempotent shutdown entry point for signals and exit handlers."""
        self._quit_app()

    def _quit_app(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._hotkey_stop.set()
        if self._voice_input is not None:
            self._voice_input.stop()
        self._stop_barge_in()
        self.input_source.shutdown()
        if self._tray_icon is not None:
            try:
                self._tray_icon.stop()
            except Exception:
                pass
        try:
            self.destroy()
        except Exception:
            pass

    # --- Asyncio Background Runner ---
    def start_backend(self, runner_coro_factory: Callable[[], object]) -> None:
        """Run the asyncio assistant loop in a dedicated daemon thread."""

        async def _voice_pump() -> None:
            if self._voice_input is None:
                return
            while True:
                if self.mic_muted:
                    await asyncio.sleep(0.15)
                    continue
                self.schedule_status("Listening...")
                text = await self._voice_input.get_input()
                if text is None:
                    break
                if not self.mic_muted and text:
                    self.after(0, lambda t=text: self._add_bubble(t, is_user=True))
                    self.schedule_status("Thinking...")
                    self.input_source.submit_text(text)

        async def _supervisor() -> None:
            tasks = [asyncio.create_task(runner_coro_factory(), name="assistant-loop")]
            if self._voice_input is not None:
                tasks.append(asyncio.create_task(_voice_pump(), name="voice-pump"))
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in tasks:
                if not t.done():
                    t.cancel()

        def _thread_main() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            self.input_source.bind_loop(loop)
            try:
                loop.run_until_complete(_supervisor())
            finally:
                loop.close()

        self._worker_thread = threading.Thread(
            target=_thread_main, daemon=True, name="asyncio-backend"
        )
        self._worker_thread.start()
