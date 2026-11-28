import time
import wave
import collections
import sounddevice as sd
import webrtcvad

RATE = 16000
FRAME_MS = 30
FRAME = RATE * FRAME_MS // 1000


def record(path="mic.wav", silence_ms=300, max_s=15, wait_s=8, aggressiveness=2):
    """Record from the mic. Start on speech, stop after silence_ms of silence.
    Returns the wav path, or None if nobody spoke within wait_s seconds."""
    vad = webrtcvad.Vad(aggressiveness)
    pre = collections.deque(maxlen=10)  # ~300 ms before speech starts
    frames = []
    started = False
    silent = 0
    t0 = time.time()
    t_speech = None
    with sd.RawInputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=FRAME) as stream:
        while True:
            data, _ = stream.read(FRAME)
            data = bytes(data)
            speech = vad.is_speech(data, RATE)
            if not started:
                pre.append(data)
                if speech:
                    started = True
                    t_speech = time.time()
                    frames.extend(pre)
                    print("speech detected...")
                elif time.time() - t0 > wait_s:
                    return None
            else:
                frames.append(data)
                if speech:
                    silent = 0
                else:
                    silent += FRAME_MS
                    if silent >= silence_ms:
                        break
                if time.time() - t_speech > max_s:
                    break
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(b"".join(frames))
    return path


if __name__ == "__main__":
    from stt import transcribe

    SILENCE_MS = 300
    print("Speak now (Egyptian Arabic)...")
    path = record(silence_ms=SILENCE_MS)
    if path is None:
        print("No speech detected.")
    else:
        text, took = transcribe(path)
        print("TEXT:", text)
        print("end-of-speech wait:", SILENCE_MS / 1000, "s")
        print("STT time:", round(took, 2), "s")
        print("total after you stop:", round(SILENCE_MS / 1000 + took, 2), "s")
