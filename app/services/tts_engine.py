"""
tts_engine.py  —  Generic TTS  (Latency-Optimized)
====================================================

Primary: edge-tts  (Microsoft Edge TTS via WebSocket, ~150-300ms TTFT)
         - Free, no API key, supports Hindi/Indic via multilingual voices
         - Returns streaming audio; first chunk arrives in ~150ms

Fallback: Parler-TTS (original, ~8-15s) — kept for offline / GPU environments
         where edge-tts is unavailable.

Why edge-tts instead of Parler for the streaming pipeline:
  - Parler-TTS generates the ENTIRE audio tensor, then writes to disk, then
    the pipeline reads it back — 8-15s minimum even on GPU.
  - edge-tts streams PCM/MP3 over WebSocket; first audio arrives in <300ms.
  - For voice cloning (tts_cloning.py), CosyVoice is still used when available.

Install: pip install edge-tts
"""

import asyncio
import io
import os
import uuid
import threading
import soundfile as sf
import numpy as np

# ── Persistent event loop for edge-tts (same pattern as translator_gemini) ───
_TTS_LOOP = asyncio.new_event_loop()

def _start_tts_loop():
    asyncio.set_event_loop(_TTS_LOOP)
    _TTS_LOOP.run_forever()

threading.Thread(target=_start_tts_loop, daemon=True, name="tts-loop").start()

# ── Voice map for Indic languages ─────────────────────────────────────────────
# edge-tts voices: https://docs.microsoft.com/en-us/azure/cognitive-services/speech-service/language-support
EDGE_VOICE_MAP = {
    "hi":  "hi-IN-SwaraNeural",      # Hindi
    "bn":  "bn-IN-TanishaaNeural",   # Bengali
    "ta":  "ta-IN-PallaviNeural",    # Tamil
    "te":  "te-IN-ShrutiNeural",     # Telugu
    "kn":  "kn-IN-SapnaNeural",      # Kannada
    "ml":  "ml-IN-SobhanaNeural",    # Malayalam
    "mr":  "mr-IN-AarohiNeural",     # Marathi
    "gu":  "gu-IN-DhwaniNeural",     # Gujarati
    "pa":  "pa-IN-OjaswanNeural",    # Punjabi
    "ur":  "ur-PK-UzmaNeural",       # Urdu
    "en":  "en-US-AriaNeural",       # English
}

DEFAULT_VOICE = "hi-IN-SwaraNeural"

# ── edge-tts availability check ───────────────────────────────────────────────
try:
    import edge_tts
    _EDGE_TTS_OK = True
except ImportError:
    _EDGE_TTS_OK = False
    print("[tts_engine] edge-tts not installed — pip install edge-tts")
    print("[tts_engine] Falling back to Parler-TTS (slow).")

# ── Parler-TTS (original, heavy fallback) ────────────────────────────────────
_parler_model     = None
_parler_tokenizer = None
_parler_desc_tok  = None
_parler_device    = None

def _load_parler():
    global _parler_model, _parler_tokenizer, _parler_desc_tok, _parler_device
    if _parler_model is not None:
        return
    import torch
    from transformers import AutoTokenizer
    from parler_tts import ParlerTTSForConditionalGeneration
    _parler_device = "cuda" if torch.cuda.is_available() else "cpu"
    _parler_model  = ParlerTTSForConditionalGeneration.from_pretrained(
        "ai4bharat/indic-parler-tts"
    ).to(_parler_device)
    _parler_tokenizer = AutoTokenizer.from_pretrained("ai4bharat/indic-parler-tts")
    _parler_desc_tok  = AutoTokenizer.from_pretrained(
        _parler_model.config.text_encoder._name_or_path
    )
    print("[tts_engine] Parler-TTS loaded (slow path).")


# ── Main speak() function ─────────────────────────────────────────────────────

def speak(text: str, lang_hint: str = "hi") -> str:
    """
    Synthesise text. Returns path to WAV file.

    Uses edge-tts when available (fast, <300ms first audio).
    Falls back to Parler-TTS when edge-tts is missing (slow, 8-15s).
    """
    if _EDGE_TTS_OK:
        return _speak_edge(text, lang_hint)
    return _speak_parler(text)


def _speak_edge(text: str, lang_hint: str = "hi") -> str:
    """edge-tts: streams MP3 from Microsoft, converts to WAV, saves."""
    voice = EDGE_VOICE_MAP.get(lang_hint, DEFAULT_VOICE)

    async def _generate():
        communicate = edge_tts.Communicate(text, voice)
        mp3_buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                mp3_buf.write(chunk["data"])
        mp3_buf.seek(0)
        return mp3_buf

    fut = asyncio.run_coroutine_threadsafe(_generate(), _TTS_LOOP)
    mp3_buf = fut.result(timeout=10.0)

    # Convert MP3 → WAV (soundfile can read MP3 via libsndfile if ffmpeg present)
    # Fallback: write MP3 directly if WAV conversion fails
    file = f"speech_{uuid.uuid4()}.wav"
    try:
        import subprocess, tempfile
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(mp3_buf.read())
            mp3_path = f.name
        subprocess.run(
            ["ffmpeg", "-y", "-i", mp3_path, "-ar", "16000", "-ac", "1", file],
            check=True, capture_output=True
        )
    except Exception:
        # If ffmpeg missing: save as mp3 and let the player handle it
        file = f"speech_{uuid.uuid4()}.mp3"
        mp3_buf.seek(0)
        with open(file, "wb") as f:
            f.write(mp3_buf.read())

    return file


def _speak_parler(text: str) -> str:
    """Parler-TTS fallback (slow — used only when edge-tts is unavailable)."""
    import torch
    _load_parler()
    description = "A clear conversational voice."
    desc    = _parler_desc_tok(description, return_tensors="pt").to(_parler_device)
    prompt  = _parler_tokenizer(text, return_tensors="pt").to(_parler_device)
    with torch.no_grad():
        audio = _parler_model.generate(
            input_ids=desc.input_ids,
            attention_mask=desc.attention_mask,
            prompt_input_ids=prompt.input_ids,
            prompt_attention_mask=prompt.attention_mask,
            do_sample=True,
        )
    audio = audio.cpu().numpy().squeeze()
    file  = f"speech_{uuid.uuid4()}.wav"
    sf.write(file, audio, _parler_model.config.sampling_rate)
    return file
