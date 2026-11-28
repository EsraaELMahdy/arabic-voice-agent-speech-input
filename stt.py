import io
import os
import time
import groq
import soundfile as sf
from dotenv import load_dotenv
from groq import Groq

load_dotenv("app.env")
_client = Groq(api_key=os.environ["GROQ_API_KEY"])

MODEL = "whisper-large-v3"


def _to_ogg(path):
    """Compress a wav file to OGG/Vorbis in memory (about 6x smaller upload, much faster STT)."""
    data, rate = sf.read(path, dtype="int16")
    buf = io.BytesIO()
    sf.write(buf, data, rate, format="OGG", subtype="VORBIS")
    return buf.getvalue()


def transcribe(path):
    """Take an audio file path, return (text, seconds). Seconds include compression + API call."""
    prep_start = time.time()
    if path.lower().endswith(".wav"):
        audio, name = _to_ogg(path), "audio.ogg"
    else:
        with open(path, "rb") as f:
            audio = f.read()
        name = os.path.basename(path)
    prep = time.time() - prep_start
    for _ in range(5):
        try:
            start = time.time()
            r = _client.audio.transcriptions.create(
                file=(name, audio),
                model=MODEL,
                language="ar",
            )
            return r.text.strip(), prep + (time.time() - start)
        except groq.RateLimitError:
            time.sleep(20)
    raise RuntimeError("Groq rate limit: try again later")


if __name__ == "__main__":
    import sys
    text, seconds = transcribe(sys.argv[1])
    print(text)
    print("time:", round(seconds, 2), "s")