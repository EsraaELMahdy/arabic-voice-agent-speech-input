import asyncio
import os
import sys
import time
import uuid

import config  
import prompts
from agent import VoiceAgent, pop_chunks
from alaa_voice.tts import stream_mp3
from knowledge import FAQ_ENTRIES
from mic import record
from stt import transcribe
from messaging_bridge import build_tool_functions

SILENCE_MS = 300
VOICE = "female"  


def fixed_sentences():
    """Every sentence the agent can say without the LLM (FAQ fast path + fixed messages)."""
    texts = []
    for entry in FAQ_ENTRIES:
        if "match" in entry:
            chunks, rest = pop_chunks(entry["a"], is_first=True)
            texts += chunks + ([rest.strip()] if rest.strip() else [])
    texts += [m for m in prompts.MESSAGES.values() if "{" not in m]
    return list(dict.fromkeys(texts))


async def synth(text):
    """Return (mp3_bytes, time_when_first_audio_arrived). Cached sentences return at once."""
    first_at = None
    parts = []
    async for part in stream_mp3(text, VOICE):
        if first_at is None:
            first_at = time.perf_counter()
        parts.append(part)
    return b"".join(parts), first_at


async def prepare_cache():
    """Synthesize all fixed sentences once, so Alaa's in-memory cache serves them instantly."""
    limit = asyncio.Semaphore(3)
    failed = 0

    async def one(text):
        nonlocal failed
        async with limit:
            try:
                await synth(text)
            except Exception:
                failed += 1

    texts = fixed_sentences()
    await asyncio.gather(*(one(t) for t in texts))
    return len(texts), failed


async def main():
    sys.stdout.reconfigure(encoding="utf-8")
    agent = VoiceAgent(tool_functions=build_tool_functions())
    session = f"full-{uuid.uuid4().hex[:6]}"
    print("Model:", config.LLM_MODEL, "| voice:", VOICE)

    t = time.perf_counter()
    total, failed = await prepare_cache()
    print(f"TTS cache ready: {total} fixed sentences ({failed} failed) in {time.perf_counter() - t:.1f}s")
    print("Press Enter, then speak. Ctrl+C to quit.\n")

    while True:
        try:
            input("Enter to record > ")
        except (EOFError, KeyboardInterrupt):
            break
        print("Speak now...")
        path = await asyncio.to_thread(record, silence_ms=SILENCE_MS)
        if path is None:
            print("No speech detected.\n")
            continue
        text, stt_s = await asyncio.to_thread(transcribe, path)
        print("YOU  :", text)

        t0 = time.perf_counter()
        agent_first = None
        tasks = []
        async for event in agent.stream_turn(session, text):
            kind = event["type"]
            if kind == "text_chunk":
                now = time.perf_counter() - t0
                if agent_first is None:
                    agent_first = now
                print(f"  [{now:4.2f}s] AGENT: {event['text']}")
                tasks.append(asyncio.create_task(synth(event["text"])))
            elif kind == "tool_status":
                print("  [tool]", event["tool"], event["status"])
            elif kind == "escalation":
                print("  [ESCALATION]", event["reason"], "-", event["summary"])
            elif kind == "error":
                print("  [ERROR]", event["kind"])
        if not tasks:
            continue

        try:
            results = await asyncio.gather(*tasks)
        except Exception as error:
            print("TTS failed:", type(error).__name__, error, "\n")
            continue

        first_audio = results[0][1] - t0
        tts_part = first_audio - agent_first
        wait = SILENCE_MS / 1000
        total = wait + stt_s + first_audio
        source = "from cache" if tts_part < 0.05 else "live TTS"
        print(f"\nWait {wait:.2f}s + STT {stt_s:.2f}s + agent first sentence {agent_first:.2f}s "
              f"+ TTS first audio {tts_part:.2f}s ({source})")
        print(f"= {total:.2f}s until the first audio fragment is available "
              f"(player buffering not included)\n")

        with open("reply.mp3", "wb") as f:
            f.write(b"".join(r[0] for r in results))
        os.startfile("reply.mp3")


if __name__ == "__main__":
    asyncio.run(main())