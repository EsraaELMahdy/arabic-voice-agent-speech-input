# Integration notes for the backend / UI (Malk)

How the three finished parts are called. `full_loop.py` is a **working, tested** example of the whole chain
(mic -> STT -> agent -> TTS) in a terminal. Read it first, then port the same calls into FastAPI.

    audio -> stt.transcribe(path) -> agent.stream_turn(session_id, text) -> tts.stream_mp3(text) -> audio

## 1. Speech input (Esraa): `stt.py`, `mic.py`

    from stt import transcribe
    text, seconds = transcribe("audio.ogg")      # returns (text, api_seconds)

* Accepts ogg / webm / mp3 / m4a / flac as-is. WAV is compressed to OGG internally (smaller upload = faster).
  A browser recording (webm/opus) can be saved to a temp file and passed directly.
* `mic.py` (`record()`) is only for local microphone testing. In the web app the browser records the audio,
  so you do **not** need `mic.py` or VAD on the server unless you want server-side end-of-speech detection.
* `transcribe` and `record` are **blocking**. Inside `async def` always call them with `asyncio.to_thread(...)`.
  Calling them directly in the event loop made STT grow from 0.4 s to 2-6 s in our tests.
* `stt.py` reads `GROQ_API_KEY` from the environment (it calls `load_dotenv("app.env")`). In the full project,
  import `config` first so the project `.env` is loaded, or change that line to `load_dotenv()`.
* Warm-up: call `transcribe` once at server start-up with a short file. The first call of a process is slower (~1.1 s).
* Install: `pip install -r requirements-stt.txt` (needs `soundfile`).

## 2. Agent (Mariam)

    async for event in agent.stream_turn(session_id, text):
        # event["type"]: text_chunk | tool_status | escalation | error | done

Send each `text_chunk` to TTS as soon as it arrives (do not wait for `done`).
One `session_id` per browser session. Handle `escalation` events in the backend (the agent only says a human will be asked).

## 3. Voice output (Alaa): `alaa_voice` package

    from alaa_voice.tts import stream_mp3, warmup
    async for mp3_bytes in stream_mp3(text, voice="ar-EG-SalmaNeural"):
        ...  # send to the browser as they arrive

* Call `await warmup()` at start-up (FastAPI startup event).
* Fixed sentences (FAQ answers, fixed confirmations) should be pre-synthesized at start-up and served from memory
  (see `fixed_sentences()` / `prepare_cache()` in `full_loop.py`). This gave 0 s TTS for those answers.
* Default provider is Edge TTS (free, unofficial). Azure Speech is optional and disabled unless
  `AZURE_SPEECH_KEY` and `AZURE_SPEECH_REGION` are set; it has not been measured yet.

## Measured delay (end of speech -> first audio fragment, single runs)

| Path | Total |
|---|---|
| FAQ answer, cached audio | 0.7 - 1.1 s |
| LLM answer, live TTS | 2.6 - 3.1 s (TTS is 1.3 - 1.7 s of it) |

## Do not commit
`.env` / `app.env` (API keys). Each person uses their own Groq key.
