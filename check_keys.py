"""Standalone API health-check script for Groq STT, Gemini LLM, and Fish Audio TTS."""

from __future__ import annotations

import asyncio
import os
import sys
import time

import aiohttp
from dotenv import load_dotenv

FISH_TTS_URL = "https://api.fish.audio/v1/tts"


def _mask_key(key: str) -> str:
    if not key:
        return "<unset>"
    if len(key) <= 8:
        return "***"
    return f"{key[:4]}...{key[-4:]}"


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


async def _check_groq(
    session: aiohttp.ClientSession,
    proxy_url: str | None,
) -> tuple[bool, str]:
    api_key = os.getenv("STT_API_KEY", "").strip()
    base_url = os.getenv("STT_API_BASE_URL", "https://api.groq.com/openai/v1").strip().rstrip("/")
    stt_model = os.getenv("STT_MODEL", "whisper-large-v3-turbo").strip()

    if not api_key:
        return True, "[SKIP] Groq STT: STT_API_KEY is not set"

    url = f"{base_url}/models"
    t0 = time.perf_counter()
    try:
        async with session.get(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            proxy=proxy_url,
        ) as resp:
            ms = int((time.perf_counter() - t0) * 1000)
            if resp.status != 200:
                body = (await resp.content.read(300)).decode("utf-8", errors="replace").strip()
                return False, f"[FAIL] Groq STT ({_mask_key(api_key)}) HTTP {resp.status} ({ms} ms): {body}"
            payload = await resp.json()
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        return False, f"[FAIL] Groq STT ({_mask_key(api_key)}) ({ms} ms): {exc}"

    models = {m.get("id") for m in payload.get("data", []) if isinstance(m, dict)}
    if stt_model and stt_model not in models:
        return False, (
            f"[FAIL] Groq STT ({_mask_key(api_key)}) HTTP 200 ({ms} ms): "
            f"model '{stt_model}' not found in available models"
        )
    return True, f"[OK]   Groq STT ({_mask_key(api_key)}): model '{stt_model}' available ({ms} ms)"


def _llm_provider_label(base_url: str) -> str:
    lower = base_url.lower()
    if "mistral.ai" in lower:
        return "Mistral LLM"
    if "generativelanguage.googleapis.com" in lower:
        return "Gemini LLM"
    return "LLM API"


async def _check_llm(
    session: aiohttp.ClientSession,
    proxy_url: str | None,
) -> tuple[bool, str]:
    api_key = os.getenv("LLM_API_KEY", "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
    base_url = (
        os.getenv("API_BASE_URL", "https://api.mistral.ai/v1")
        .strip()
        .rstrip("/")
    )
    llm_model = (
        os.getenv("LLM_MODEL", "").strip()
        or os.getenv("GEMINI_MODEL", "mistral-small-latest").strip()
    )
    label = _llm_provider_label(base_url)

    if not api_key:
        return True, f"[SKIP] {label}: LLM_API_KEY / GEMINI_API_KEY is not set"

    url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    body_json = {
        "model": llm_model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 5,
    }
    t0 = time.perf_counter()
    try:
        async with session.post(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=body_json,
            proxy=proxy_url,
        ) as resp:
            ms = int((time.perf_counter() - t0) * 1000)
            if resp.status != 200:
                err = (await resp.content.read(300)).decode("utf-8", errors="replace").strip()
                return False, f"[FAIL] {label} ({_mask_key(api_key)}) HTTP {resp.status} ({ms} ms): {err}"
            await resp.read()
    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        return False, f"[FAIL] {label} ({_mask_key(api_key)}) ({ms} ms): {exc}"

    return True, f"[OK]   {label} ({_mask_key(api_key)}): model '{llm_model}' responded ({ms} ms)"


async def _check_fish(
    session: aiohttp.ClientSession,
    proxy_url: str | None,
) -> tuple[bool, str]:
    api_key = os.getenv("FISH_API_KEY", "").strip()
    fish_model = os.getenv("FISH_MODEL", "s2.1-pro-free").strip()
    voice_id = os.getenv("FISH_VOICE_ID", "").strip()

    if not api_key:
        return True, "[SKIP] Fish Audio TTS: FISH_API_KEY is not set"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if fish_model:
        headers["model"] = fish_model

    payload: dict[str, str] = {"text": "Тест.", "format": "mp3"}
    if voice_id:
        payload["reference_id"] = voice_id

    t0 = time.perf_counter()
    try:
        async with session.post(
            FISH_TTS_URL,
            headers=headers,
            json=payload,
            proxy=proxy_url,
        ) as resp:
            ms = int((time.perf_counter() - t0) * 1000)
            if resp.status != 200:
                err = (await resp.content.read(300)).decode("utf-8", errors="replace").strip()
                return False, f"[FAIL] Fish Audio TTS ({_mask_key(api_key)}) HTTP {resp.status} ({ms} ms): {err}"
            data = await resp.read()
            size = len(data)
            del data
    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        return False, f"[FAIL] Fish Audio TTS ({_mask_key(api_key)}) ({ms} ms): {exc}"

    if size == 0:
        return False, f"[FAIL] Fish Audio TTS ({_mask_key(api_key)}) ({ms} ms): empty audio response"
    return True, f"[OK]   Fish Audio TTS ({_mask_key(api_key)}): {size} bytes synthesized ({ms} ms)"


async def main() -> int:
    _configure_stdio()
    load_dotenv()
    proxy_url = os.getenv("PROXY_URL", "").strip() or None
    timeout = aiohttp.ClientTimeout(total=10, sock_connect=5, sock_read=10)

    print(f"Checking Capri API keys (proxy: {proxy_url or 'system/direct'})...")
    async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
        results = await asyncio.gather(
            _check_groq(session, proxy_url),
            _check_llm(session, proxy_url),
            _check_fish(session, proxy_url),
        )

    all_ok = True
    for ok, line in results:
        print(line)
        if not ok:
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
