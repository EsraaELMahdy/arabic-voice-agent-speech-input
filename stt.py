import io
import os
import re
import sys
import time

import soundfile as sf
from dotenv import load_dotenv
from groq import Groq

load_dotenv("app.env")
client = Groq(api_key=os.environ["GROQ_API_KEY"])
MODEL = "whisper-large-v3"


def join_digit_groups(text):
    def join(match):
        digits = match.group().replace("-", "")
        return digits if len(digits) >= 7 else match.group()

    return re.sub(r"\d+(?:-\d+)+", join, text)


def fix_email(text):
    text = re.sub(r"(?i)(\w)\s*(?:at|@)\s*(gmail|outlook|hotmail|yahoo|icloud)\b", r"\1@\2", text)
    return re.sub(r"(?i)\s*dot\s*com", ".com", text)


def to_ogg(path):
    data, rate = sf.read(path, dtype="int16")
    buffer = io.BytesIO()
    sf.write(buffer, data, rate, format="OGG", subtype="VORBIS")
    return buffer.getvalue()


def transcribe(path):
    start = time.time()
    if path.lower().endswith(".wav"):
        audio, name = to_ogg(path), "audio.ogg"
    else:
        with open(path, "rb") as file:
            audio = file.read()
        name = os.path.basename(path)
    result = client.audio.transcriptions.create(
        file=(name, audio),
        model=MODEL,
        language="ar",
        prompt="example123@gmail.com",
    )
    text = fix_email(join_digit_groups(result.text.strip()))
    return text, time.time() - start


if __name__ == "__main__":
    text, seconds = transcribe(sys.argv[1])
    print(text)
    print("time:", round(seconds, 2), "s")