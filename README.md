# Capri — Lightweight Windows Voice Assistant

A fast, low-RAM(+-70) desktop voice assistant for Windows powered by **Gemini**, **faster-whisper** (CPU `int8`), **webrtcvad**, **edge-tts**, and **customtkinter**.

## 3-Step Windows Quickstart

1. **Install:** Double-click `install.bat` (or run `.\install.bat` in PowerShell). It automatically installs `uv` if missing, provisions Python 3.12 in `.venv`, installs dependencies from `requirements.txt`, copies `.env.example` to `.env`, and creates a `Capri` shortcut on your Desktop.
2. **Configure:** Open `.env` and set your `GEMINI_API_KEY`(Or no Gemini) (optionally adjust `GEMINI_MODEL`, `TTS_VOICE`, `WHISPER_MODEL`, `VOICE_MODE`, `SYSTEM_PROMPT`, and `MAX_HISTORY_MESSAGES`).
3. **Launch:** Double-click the **Capri** Desktop shortcut (or `Capri.vbs`) to start silently without a console window.

### CLI / Text Mode

```powershell
.\.venv\Scripts\Activate.ps1
python capri.py --cli
python capri.py --text
```
