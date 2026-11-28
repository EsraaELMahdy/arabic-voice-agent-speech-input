"""Interactive terminal for testing the agent with the REAL LLM (tools are MOCKS: nothing is sent).

Commands:  /new  new session   /session NAME  switch session   /memory  show history
           /pending  show pending action   /quit
Set LOG_LEVEL=INFO in .env to see more logs (errors and warnings are always shown).
"""
import asyncio
import logging
import sys
import uuid

import config
from agent import VoiceAgent


def print_event(event: dict, started_at: float, loop) -> None:
    kind = event["type"]
    if kind == "text_chunk":
        print(f"  [{loop.time() - started_at:5.2f}s] AGENT> {event['text']}")
    elif kind == "tool_status":
        extra = {k: v for k, v in event.items() if k not in ("type", "tool", "status")}
        print(f"  [tool] {event['tool']}: {event['status']} {extra if extra else ''}")
    elif kind == "escalation":
        print(f"  [ESCALATION] reason={event['reason']} summary={event['summary']}")
    elif kind == "error":
        print(f"  [ERROR] {event['kind']} (fallback response used)")
    elif kind == "done":
        m = event["metrics"]
        fmt = lambda v: "-" if v is None else f"{v:.2f}s"  # noqa: E731
        print(f"  [latency] source={event['source']} | first event {fmt(m.get('first_event_s'))} | "
              f"first token {fmt(m.get('first_token_s'))} | first chunk {fmt(m.get('first_chunk_s'))} | "
              f"total {fmt(m.get('total_s'))} | tool {fmt(m.get('tool_s'))}")
        if event["source"] != "faq" and "finish_reason" in m:
            print(f"  [llm] finish_reason={m['finish_reason']} reasoning_chars={m['reasoning_chars']}")


async def main() -> None:
    # Arabic output needs UTF-8. Use Windows Terminal and run: chcp 65001
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=config.LOG_LEVEL, format="  [log %(levelname)s] %(message)s")
    agent = VoiceAgent()
    loop = asyncio.get_running_loop()
    session_id = f"cli-{uuid.uuid4().hex[:6]}"
    print("Arabic voice agent - terminal test. Email/Telegram tools are MOCKS (nothing is really sent).")
    print(f"Model: {config.LLM_MODEL} | reasoning_effort: {config.REASONING_EFFORT} | FAQ fast path: {config.FAQ_FAST_PATH}")
    print(f"Session: {session_id}   (/new, /session NAME, /memory, /pending, /quit)\n")

    while True:
        try:
            text = (await asyncio.to_thread(input, f"[{session_id}] YOU> ")).strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/quit":
            break
        if text == "/new":
            session_id = f"cli-{uuid.uuid4().hex[:6]}"
            print(f"New session: {session_id}")
            continue
        if text.startswith("/session "):
            session_id = text.split(maxsplit=1)[1]
            print(f"Switched to session: {session_id}")
            continue
        if text == "/memory":
            session = agent.sessions.get(session_id)
            for message in (session.history if session else []):
                print(f"  {message['role']}: {message['content']}")
            continue
        if text == "/pending":
            session = agent.sessions.get(session_id)
            print(f"  {session.pending if session else None}")
            continue
        if not text:
            continue

        started_at = loop.time()
        async for event in agent.stream_turn(session_id, text):
            print_event(event, started_at, loop)


if __name__ == "__main__":
    asyncio.run(main())
