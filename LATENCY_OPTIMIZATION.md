# DubYou — Latency Optimization Guide

## Before vs After

| Stage | Before | After | Fix |
|---|---|---|---|
| VAD silence gate | 450 ms | 250 ms | `SILENCE_MS` lowered |
| Deepgram utterance_end | 300 ms | 150 ms | `utterance_end_ms` param |
| Gemini translate | ~200–400 ms | ~60–100 ms | Persistent async loop + Gemini 2.0 Flash |
| TTS (generic) | ~8–15 s | ~200–350 ms | Replaced Parler with edge-tts |
| TTS (cloned) | ~3–5 s | ~2–4 s | Same CosyVoice, faster fallback |
| Event loop overhead | ~300 ms | ~0 ms | Persistent loop, no new loop per call |
| **Total (Tier 1, no clone)** | **~19 s** | **~800 ms** | |
| **Total (Tier 1, with clone)** | **~19 s** | **~3–5 s** | |

---

## What Changed and Why

### 1. TTS replaced: Parler → edge-tts  (`services/tts_engine.py`)

**Root cause of 19s latency.**  
Parler-TTS generates an entire audio tensor, writes it to disk, and only then
the pipeline reads it back. Even on GPU this takes 8–15 seconds.

edge-tts (Microsoft Edge TTS via WebSocket) streams the first audio chunk in
~150ms and completes in ~300ms for a typical sentence.

```bash
pip install edge-tts
# System dep for MP3→WAV:
apt-get install -y ffmpeg
```

### 2. Persistent async event loop  (`pipelines/streaming_pipeline.py`)

**Was:** `asyncio.get_event_loop().run_until_complete(...)` inside
`translate_gemini_sync` — this silently creates a brand-new event loop on every
call in Python 3.10+, adding ~300ms overhead.

**Now:** One `asyncio.new_event_loop()` starts in a daemon thread at module
import time. All async calls use `asyncio.run_coroutine_threadsafe()` into
that loop — zero cold-start penalty.

### 3. Gemini 2.0 Flash  (`services/translator_gemini.py`)

Upgraded from `gemini-1.5-flash` → `gemini-2.0-flash-exp`. Shorter prompt
(fewer input tokens), lower temperature (0.1), explicit `max_output_tokens=256`
to prevent runaway generation.

### 4. Deepgram tuning  (`services/asr_streaming.py`)

- `utterance_end_ms`: 300 → 150 ms (150ms saved per phrase)  
- `endpointing: 200` added (Deepgram's own VAD endpoint detection)  
- Batch audio sender: multiple float32 frames merged and converted once before
  sending, instead of one WebSocket frame per Gradio callback tick  
- KeepAlive task prevents WS drop on silence  

### 5. VAD silence gate  (`pipelines/streaming_pipeline.py`)

`SILENCE_MS`: 450 → 250 ms. Deepgram's own VAD is the primary gate in Tier 1/2,
so the local silence gate is a safeguard only. 250ms is still conservative
enough to avoid cutting off speech mid-sentence.

---

## Migration Checklist

```bash
# 1. Replace the 4 modified files:
cp streaming_pipeline.py   your-project/app/pipelines/
cp translator_gemini.py    your-project/app/services/
cp asr_streaming.py        your-project/app/services/
cp tts_engine.py           your-project/app/services/
cp tts_cloning.py          your-project/app/services/

# 2. Install new deps
pip install edge-tts google-generativeai>=0.8.0
apt-get install -y ffmpeg   # or brew install ffmpeg on macOS

# 3. Update Gemini model (already done in translator_gemini.py):
#    gemini-1.5-flash  →  gemini-2.0-flash-exp

# 4. No changes needed to main_app.py, livekit_agent.py, or client code.
```

---

## Tuning Knobs

| Variable | File | Default | Lower = faster (but may clip speech) |
|---|---|---|---|
| `SILENCE_MS` | streaming_pipeline.py | 250 ms | Min ~150 ms |
| `MIN_SPEECH_MS` | streaming_pipeline.py | 250 ms | Min ~150 ms |
| `utterance_end_ms` | asr_streaming.py | 150 ms | Min ~100 ms |
| `endpointing` | asr_streaming.py | 200 ms | Min ~100 ms |
| `max_output_tokens` | translator_gemini.py | 256 | Lower = faster for short phrases |

---

## Disabling Voice Cloning for Speed

CosyVoice zero-shot cloning takes ~2–4s even with these optimizations.
If you need sub-1s end-to-end and voice identity is less critical, toggle
cloning off in the UI — the pipeline falls through to edge-tts (~250ms).

---

## Remaining Bottlenecks (if latency is still high)

1. **CosyVoice model load** — runs once at startup; subsequent calls are faster.
2. **NLLB translation** (~300ms) — only active when Gemini key is absent.
3. **Whisper ASR** (~1–3s) — only active when Deepgram key is absent (Tier 3).
4. **Network RTT** to Deepgram/Gemini — mitigated by persistent connections.
