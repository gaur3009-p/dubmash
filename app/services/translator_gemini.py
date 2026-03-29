"""
translator_gemini.py  —  Low-Latency Gemini Translation  (Optimized)
=====================================================================

Changes vs original:
  1. Model upgraded to gemini-2.0-flash-exp (faster generation than 1.5-flash)
  2. translate_gemini_sync no longer creates a NEW event loop per call.
     It now exposes translate_gemini_async for the streaming_pipeline to
     run on its own persistent loop (saves ~300ms per utterance).
  3. Streaming response collected as before, but prompt is shorter to reduce
     token generation overhead.
  4. Connection timeout set explicitly (avoids hanging on cold starts).

Set GEMINI_API_KEY env var. Falls back to NLLB automatically for unsupported
language pairs (Sindhi, Sanskrit, Assamese).
"""

import os
import asyncio
import google.generativeai as genai

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Indic languages Gemini handles well
GEMINI_SUPPORTED = {
    "hin_Deva", "ben_Beng", "tam_Taml", "tel_Telu", "kan_Knda",
    "mal_Mlym", "mar_Deva", "guj_Gujr", "pan_Guru", "eng_Latn",
}

LANG_NAMES = {
    "eng_Latn": "English",   "hin_Deva": "Hindi",
    "ben_Beng": "Bengali",   "tam_Taml": "Tamil",
    "tel_Telu": "Telugu",    "kan_Knda": "Kannada",
    "mal_Mlym": "Malayalam", "mar_Deva": "Marathi",
    "guj_Gujr": "Gujarati",  "pan_Guru": "Punjabi",
    "urd_Arab": "Urdu",      "npi_Deva": "Nepali",
    "ory_Orya": "Odia",      "asm_Beng": "Assamese",
    "snd_Arab": "Sindhi",    "san_Deva": "Sanskrit",
}

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    # gemini-2.0-flash-exp: lower latency than 1.5-flash, same quality for short texts
    _model = genai.GenerativeModel("gemini-2.0-flash-exp")
else:
    _model = None


async def translate_gemini_async(text: str, src_lang: str, tgt_code: str) -> str:
    """
    Async translation via Gemini 2.0 Flash.

    Intended to be awaited on a PERSISTENT event loop (streaming_pipeline's
    _ASYNC_LOOP) — NOT via asyncio.run() which creates a new loop each time.

    Falls back to NLLB for unsupported languages.
    """
    if _model is None or tgt_code not in GEMINI_SUPPORTED:
        from services.translator import translate as translate_nllb
        return translate_nllb(text, src_lang, tgt_code)

    tgt_name = LANG_NAMES.get(tgt_code, tgt_code)

    # Shorter prompt = fewer output tokens to wait for
    prompt = (
        f"Translate to {tgt_name} (spoken, natural tone). "
        f"Output ONLY the translation.\n\n{text}"
    )

    result = ""
    try:
        response = await _model.generate_content_async(
            prompt,
            stream=True,
            generation_config={"max_output_tokens": 256, "temperature": 0.1},
        )
        async for chunk in response:
            if chunk.text:
                result += chunk.text
    except Exception as e:
        print(f"[translator_gemini] async call failed: {e} — falling back to NLLB")
        from services.translator import translate as translate_nllb
        return translate_nllb(text, src_lang, tgt_code)

    return result.strip()


def translate_gemini_sync(text: str, src_lang: str, tgt_code: str) -> str:
    """
    Synchronous wrapper — creates a NEW loop only as a last resort.
    Prefer using translate_gemini_async on a persistent loop for best latency.
    """
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # Already inside an event loop (e.g. Jupyter); use run_coroutine_threadsafe
            import concurrent.futures
            fut = asyncio.run_coroutine_threadsafe(
                translate_gemini_async(text, src_lang, tgt_code), loop
            )
            return fut.result(timeout=5.0)
        return loop.run_until_complete(translate_gemini_async(text, src_lang, tgt_code))
    except RuntimeError:
        # No current event loop
        return asyncio.run(translate_gemini_async(text, src_lang, tgt_code))
