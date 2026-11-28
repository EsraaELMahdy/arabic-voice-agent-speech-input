# Speech Input (STT + VAD)

Records from the microphone, detects the end of speech, and returns Arabic text.

## Usage

```python
from mic import record
from stt import transcribe

path = record()                  # records until the user stops talking (300 ms of silence)
text, seconds = transcribe(path) # Whisper large-v3 via Groq, returns (text, STT time in seconds)
```

`transcribe(path)` also works on any audio file (wav, ogg, mp3...).
`record()` returns `None` if nobody speaks within 8 seconds.

## Setup

```
python -m pip install -r requirements-stt.txt
```

Create `app.env` next to the code (never commit it) with:

```
GROQ_API_KEY=your_key_here
```

## Measured results (10 Egyptian-Arabic sentences, 1 speaker)

- Model: whisper-large-v3, language="ar", no prompt (the prompt gave no gain).
- Fast speech hurts accuracy; slow clear speech gave WER 0.125-0.25 on the hardest sentences.
- Latency after the user stops talking: ~0.3 s end-of-speech wait + ~0.9 s STT = ~1.2-1.5 s.
- This leaves about 1.5 s of the 3 s budget for the LLM and TTS.