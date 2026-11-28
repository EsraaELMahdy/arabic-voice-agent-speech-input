from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import config  # Loads the project .env before the STT module is imported.
from alaa_voice.tts import stream_mp3, warmup
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent import VoiceAgent
from messaging_bridge import build_tool_functions

logger = logging.getLogger("voice_backend")
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL, logging.WARNING))

VOICE = os.getenv("TTS_VOICE", "female")
MAX_AUDIO_BYTES = int(os.getenv("MAX_AUDIO_BYTES", str(15 * 1024 * 1024)))
ALLOWED_AUDIO_SUFFIXES = {".ogg", ".webm", ".mp3", ".m4a", ".flac", ".wav"}


class TextChatRequest(BaseModel):
    session_id: str = Field(min_length=1)
    text: str = Field(min_length=1, max_length=5000)


def ndjson(event: dict) -> bytes:
    """Encode one event for the streaming voice endpoint."""
    return (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent = VoiceAgent(tool_functions=build_tool_functions())
    app.state.sessions = set()

    try:
        result = await warmup(voices=(VOICE,))
        logger.info("TTS warmup: %s", result)
    except Exception:
        logger.exception("TTS warmup failed; live synthesis will still be attempted.")

    yield

    try:
        from alaa_voice.tts import aclose_tts
        await aclose_tts()
    except Exception:
        logger.exception("Error while closing TTS resources.")


app = FastAPI(
    title="Arabic Voice Customer Service API",
    version="1.0.0",
    description="FastAPI integration for STT -> AI Agent -> TTS.",
    lifespan=lifespan,
)

origins = [
    origin.strip()
    for origin in os.getenv("FRONTEND_ORIGINS", "http://localhost:5173").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_agent() -> VoiceAgent:
    agent = getattr(app.state, "agent", None)
    if agent is None:
        raise HTTPException(status_code=503, detail="The AI agent is not initialized.")
    return agent


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "agent_initialized": getattr(app.state, "agent", None) is not None,
    }


@app.post("/api/session", status_code=201)
async def create_session():
    session_id = uuid.uuid4().hex
    app.state.sessions.add(session_id)
    return {"session_id": session_id}


@app.delete("/api/session/{session_id}")
async def delete_session(session_id: str):
    if session_id not in app.state.sessions:
        raise HTTPException(status_code=404, detail="Session not found.")
    get_agent().end_session(session_id)
    app.state.sessions.discard(session_id)
    return {"status": "ended", "session_id": session_id}


@app.post("/api/text/chat")
async def text_chat(payload: TextChatRequest):
    """Text-only endpoint for testing the agent without microphone/STT/TTS."""
    if payload.session_id not in app.state.sessions:
        raise HTTPException(status_code=404, detail="Session not found. Create a session first.")

    result = await get_agent().respond(payload.session_id, payload.text)
    return result


@app.post("/api/voice/chat")
async def voice_chat(
    session_id: str = Form(...),
    audio: UploadFile = File(...),
):
    """Receive one recorded audio turn and stream NDJSON events back.

    Event types include transcript, text_chunk, audio_chunk, tool_status,
    escalation, error, tts_error, and done. audio_chunk.data is base64 MP3.
    """
    if session_id not in app.state.sessions:
        raise HTTPException(status_code=404, detail="Session not found. Create a session first.")

    suffix = Path(audio.filename or "").suffix.lower()
    if suffix not in ALLOWED_AUDIO_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported audio format. Allowed: {', '.join(sorted(ALLOWED_AUDIO_SUFFIXES))}",
        )

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="The uploaded audio file is empty.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file is too large.")

    async def event_stream() -> AsyncIterator[bytes]:
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                temp_file.write(audio_bytes)
                temp_path = temp_file.name

            def run_stt(path: str):
                from stt import transcribe
                return transcribe(path)

            transcript, stt_seconds = await asyncio.to_thread(run_stt, temp_path)
            yield ndjson({
                "type": "transcript",
                "text": transcript,
                "stt_seconds": round(stt_seconds, 3),
            })

            if not transcript.strip():
                yield ndjson({"type": "done", "source": "none", "text": ""})
                return

            agent = get_agent()
            async for event in agent.stream_turn(session_id, transcript):
                kind = event.get("type")

                if kind == "text_chunk":
                    yield ndjson({"type": "text_chunk", "text": event["text"]})
                    try:
                        async for mp3_part in stream_mp3(event["text"], VOICE):
                            yield ndjson({
                                "type": "audio_chunk",
                                "encoding": "base64",
                                "data": base64.b64encode(mp3_part).decode("ascii"),
                            })
                    except Exception as exc:
                        logger.exception("TTS failed for session %s", session_id)
                        yield ndjson({
                            "type": "tts_error",
                            "message": "Could not synthesize this response chunk.",
                            "error": type(exc).__name__,
                        })
                else:
                    yield ndjson(event)

        except Exception as exc:
            logger.exception("Voice request failed for session %s", session_id)
            yield ndjson({
                "type": "error",
                "message": "The voice request could not be completed.",
                "error": type(exc).__name__,
            })
        finally:
            if temp_path:
                try:
                    os.remove(temp_path)
                except OSError:
                    logger.warning("Could not remove temporary audio file: %s", temp_path)
            await audio.close()

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
