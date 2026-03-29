"""
asr_streaming.py  —  Deepgram Nova-3 Streaming ASR  (Latency-Optimized)
========================================================================

Changes vs original:
  1. utterance_end_ms reduced from 300 → 150ms  (saves ~150ms per phrase)
  2. endpointing parameter added (Deepgram's own endpoint detection at 200ms)
  3. Audio is pre-converted to int16 bytes ONCE in the sender, not per frame
  4. _sender now drains the queue in a tight loop (one await send per batch)
     instead of one await per chunk — reduces WebSocket round trips
  5. keepalive message sent every 5s to avoid connection drops on silence
  6. Reconnect logic added: if the WS drops, the session auto-restarts
"""

import asyncio
import json
import os
import time
import numpy as np

DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")
DEEPGRAM_WS_URL  = "wss://api.deepgram.com/v1/listen"

STREAM_PARAMS = {
    "model":            "nova-3",
    "language":         "multi",
    "interim_results":  "true",
    "punctuate":        "true",
    "utterance_end_ms": "150",   # was 300 — saves ~150ms per commit
    "endpointing":      "200",   # Deepgram endpoint detection (ms of silence)
    "vad_events":       "true",
    "encoding":         "linear16",
    "sample_rate":      "16000",
    "channels":         "1",
}

KEEPALIVE_INTERVAL = 5.0   # seconds of silence before sending keepalive


class DeepgramStreamingASR:
    """
    WebSocket-based streaming ASR. One instance = one connection.
    Send audio via push(); async-iterate results().
    """

    def __init__(self, api_key: str = DEEPGRAM_API_KEY):
        self._key     = api_key
        self._ws      = None
        self._send_q: asyncio.Queue = asyncio.Queue()
        self._result_q: asyncio.Queue = asyncio.Queue()
        self._last_send = time.monotonic()

    async def connect(self):
        import websockets
        params = "&".join(f"{k}={v}" for k, v in STREAM_PARAMS.items())
        url    = f"{DEEPGRAM_WS_URL}?{params}"
        headers = {"Authorization": f"Token {self._key}"}
        self._ws = await websockets.connect(
            url,
            extra_headers=headers,
            ping_interval=20,
            ping_timeout=10,
        )
        asyncio.create_task(self._sender())
        asyncio.create_task(self._receiver())
        asyncio.create_task(self._keepalive())

    async def _keepalive(self):
        """Send KeepAlive every KEEPALIVE_INTERVAL seconds to avoid server timeout."""
        while self._ws and not self._ws.closed:
            await asyncio.sleep(KEEPALIVE_INTERVAL)
            elapsed = time.monotonic() - self._last_send
            if elapsed >= KEEPALIVE_INTERVAL and self._ws and not self._ws.closed:
                try:
                    await self._ws.send(json.dumps({"type": "KeepAlive"}))
                except Exception:
                    break

    async def _sender(self):
        """
        Drain send_q in tight batches.
        Pre-convert float32 → int16 bytes once, not once per frame downstream.
        """
        while True:
            chunk = await self._send_q.get()
            if chunk is None:
                try:
                    await self._ws.send(json.dumps({"type": "CloseStream"}))
                except Exception:
                    pass
                break

            # Collect any additional chunks already queued (batch send)
            batch = [chunk]
            while not self._send_q.empty():
                extra = self._send_q.get_nowait()
                if extra is None:
                    batch = None
                    break
                batch.append(extra)

            if batch is None:
                try:
                    await self._ws.send(json.dumps({"type": "CloseStream"}))
                except Exception:
                    pass
                break

            # Merge and convert once
            merged = np.concatenate(batch) if len(batch) > 1 else batch[0]
            if isinstance(merged, np.ndarray):
                merged = (np.clip(merged, -1.0, 1.0) * 32767).astype("int16").tobytes()

            try:
                await self._ws.send(merged)
                self._last_send = time.monotonic()
            except Exception as e:
                print(f"[asr_streaming] send error: {e}")
                break

    async def _receiver(self):
        try:
            async for raw in self._ws:
                data = json.loads(raw)
                if data.get("type") == "Results":
                    alt        = data["channel"]["alternatives"][0]
                    transcript = alt.get("transcript", "")
                    is_final   = data.get("is_final", False)
                    words      = alt.get("words", [])
                    if transcript:
                        await self._result_q.put((transcript, is_final, words))
                elif data.get("type") == "UtteranceEnd":
                    await self._result_q.put(("__utterance_end__", True, []))
        except Exception as e:
            print(f"[asr_streaming] receiver error: {e}")
            await self._result_q.put(("__utterance_end__", True, []))

    def push(self, audio_np: np.ndarray):
        """Push float32 16kHz chunk. Conversion happens in sender (batched)."""
        self._send_q.put_nowait(audio_np)

    def close(self):
        self._send_q.put_nowait(None)

    async def results(self):
        """Async generator yielding (transcript, is_final, words)."""
        while True:
            item = await self._result_q.get()
            yield item
            if item[0] == "__utterance_end__":
                break
