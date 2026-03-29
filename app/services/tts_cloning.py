"""
tts_cloning.py  —  Voice-Cloned TTS  (Latency-Optimized)
==========================================================

Priority order:
  1. CosyVoice zero-shot  (best voice quality, ~2-4s)
  2. edge-tts fast voice  (no cloning, but ~250ms — used if CosyVoice unavailable)
  3. Parler-TTS generic   (original fallback, 8-15s — last resort)

In practice, CosyVoice is the bottleneck. If you see >4s TTS latency, it's
CosyVoice. You can disable cloning in the UI to fall through to edge-tts.
"""

import uuid
import numpy as np
import soundfile as sf

from services.voice_identity import get_latent
from services.tts_engine import speak as speak_generic   # edge-tts fast path

try:
    from cosyvoice.cli.cosyvoice import CosyVoice as _CosyVoiceClass
    # Use the faster SFT model, not the Instruct model
    _cosyvoice = _CosyVoiceClass("iic/CosyVoice-300M-SFT")
    _COSYVOICE_AVAILABLE = True
    print("[tts_cloning] CosyVoice-300M-SFT loaded ✅")
except ImportError:
    _cosyvoice = None
    _COSYVOICE_AVAILABLE = False
    print("[tts_cloning] CosyVoice not installed — using edge-tts fast fallback.")


def speak_as(text: str, speaker_id: str, lang_hint: str = "hi") -> str:
    """
    Synthesise `text` in the enrolled speaker's voice.

    Falls through: CosyVoice → edge-tts → Parler.
    """
    latent = get_latent(speaker_id)

    if _COSYVOICE_AVAILABLE and latent is not None:
        try:
            output = _cosyvoice.inference_zero_shot(
                text,
                prompt_speech_16k=latent,
            )
            file = f"speech_{uuid.uuid4()}.wav"
            sf.write(file, output["tts_speech"].numpy(), _cosyvoice.sample_rate)
            return file
        except Exception as e:
            print(f"[tts_cloning] zero-shot failed for {speaker_id!r}: {e} — falling back")

    # edge-tts fast fallback (no cloning, but only ~250ms)
    return speak_generic(text, lang_hint=lang_hint)
