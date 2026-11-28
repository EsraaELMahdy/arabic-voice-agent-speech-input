"""Low-latency Egyptian Arabic TTS with sentence pipelining, caching, and Azure/Edge streaming."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterable
from contextlib import aclosing
import inspect
import logging
import os
import re
import ssl
from typing import Literal
from xml.sax.saxutils import escape as xml_escape

logger = logging.getLogger(__name__)

VOICES = {"female": "ar-EG-SalmaNeural", "male": "ar-EG-ShakirNeural"}
Provider = Literal["auto", "azure", "edge"]

# Common Egyptian Arabic customer-service phrases that can be pre-warmed in RAM (0 ms latency).
DEFAULT_WARMUP_PHRASES = (
    "أهلاً بيك، أنا المساعد الشخصي بتاعك، أقدر أساعدك إزاي النهارده؟",
    "أهلاً بيك!",
    "ثانية واحدة، بشوفلك الموضوع ده حالاً.",
    "تحت أمرك، أقدر أساعدك في إيه تاني؟",
    "تم إرسال الرسالة بنجاح.",
    "تم إلغاء الإرسال.",
)

# Pre-compiled patterns for fast Markdown/symbol cleanup before synthesis.
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s*", re.MULTILINE)
_MD_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)
_MD_EMPHASIS_RE = re.compile(r"[*_~]+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE0F"
    "]+",
    flags=re.UNICODE,
)
_WHITESPACE_RE = re.compile(r"\s+")
_CLAUSE_BOUNDARY_RE = re.compile(r"([.!?؟،,;؛:\n]+)")

_RATE_RE = re.compile(r"^[+-]\d{1,3}%$")
_PITCH_RE = re.compile(r"^[+-]\d{1,3}Hz$")

# Targeted Egyptian Arabic diacritics & phonetic spellings for high-frequency
# colloquial words that Microsoft neural voices otherwise mispronounce in MSA.
# Note: trailing sukun (ْ) suppresses unwanted MSA case endings (e.g. أَقْدَرُ),
# and phonetic alef (ا) avoids mangled final -eh on words like النهاردا / كِدا.
_EGYPTIAN_PRONUNCIATION_MAP: dict[str, str] = {
    "إزاي": "إِزّاي",
    "ازاي": "إِزّاي",
    "النهارده": "النهاردا",
    "النهاردة": "النهاردا",
    "بكرة": "بُكْرَا",
    "بكره": "بُكْرَا",
    "إمبارح": "إِمْبَارِحْ",
    "امبارح": "إِمْبَارِحْ",
    "دلوقتي": "دِلْوَقْتِي",
    "دلوقت": "دِلْوَقْتِي",
    "بتاعك": "بِتَاعَكْ",
    "بتاعتك": "بِتَاعْتَكْ",
    "بتاعي": "بِتَاعِي",
    "بتاعه": "بِتَاعُه",
    "بتاعها": "بِتَاعْهَا",
    "بتاع": "بِتَاعْ",
    "أقدر": "أَقْدَرْ",
    "اقدر": "أَقْدَرْ",
    "تقدر": "تِقْدَرْ",
    "نقدر": "نِقْدَرْ",
    "أساعدك": "أَسَاعْدَكْ",
    "اساعدك": "أَسَاعْدَكْ",
    "نساعدك": "نِسَاعْدَكْ",
    "عايز": "عَايِزْ",
    "عايزة": "عَايْزَا",
    "عايزين": "عَايْزِينْ",
    "عاوز": "عَاوِزْ",
    "عاوزة": "عَاوْزَا",
    "عاوزين": "عَاوْزِينْ",
    "عشان": "عَشَانْ",
    "علشان": "عَلَشَانْ",
    "مفيش": "مَفِيشْ",
    "مافيش": "مَفِيشْ",
    "إيه": "إِيهْ",
    "ايه": "إِيهْ",
    "كده": "كِدَا",
    "كدة": "كِدَا",
    "كدا": "كِدَا",
    "ده": "دَه",
    "دي": "دِي",
    "دول": "دُولْ",
    "ليه": "لِيهْ",
    "فين": "فِينْ",
    "إمتى": "إِمْتَى",
    "امتى": "إِمْتَى",
    "مش": "مِشْ",
    "بس": "بَسْ",
    "حضرتك": "حَضْرِتَكْ",
    "لحضرتك": "لِحَضْرِتَكْ",
    "معاك": "مَعَاكْ",
    "معاكي": "مَعَاكِي",
    "معايا": "مَعَايَا",
    "معلش": "مَعْلِشْ",
    "ممكن": "مُمْكِنْ",
    "طبعا": "طَبْعًا",
    "ثانية": "ثَانْيَا",
    "واحدة": "وَاحْدَا",
    "شوية": "شْوَيَّا",
    "كتير": "كِتِيرْ",
    "أوي": "أَوِي",
    "اوي": "أَوِي",
    "تاني": "تَانِي",
    "برضو": "بَرْضُه",
    "بردو": "بَرْضُه",
    "برضه": "بَرْضُه",
    "حاضر": "حَاضِرْ",
    "أكيد": "أَكِيدْ",
    "اكيد": "أَكِيدْ",
    "تمام": "تَمَامْ",
    "خلاص": "خَلَاصْ",
    "ماشي": "مَاشِي",
    "أيوة": "أَيْوَا",
    "ايوة": "أَيْوَا",
    "أيوه": "أَيْوَا",
    "ايوه": "أَيْوَا",
    "بشوفلك": "بَشُوفْلَكْ",
    "هشوفلك": "هَشُوفْلَكْ",
    "هتأكدلك": "هَتْأَكِّدْلَكْ",
    "أبعتلك": "أَبْعَتْلَكْ",
    "ابعتلك": "أَبْعَتْلَكْ",
    "هبعتلك": "هَبْعَتْلَكْ",
    "أبعته": "أَبْعَتُه",
    "ابعته": "أَبْعَتُه",
    "أبعتها": "أَبْعَتْهَا",
    "ابعتها": "أَبْعَتْهَا",
    "ألغيه": "أَلْغِيهْ",
    "الغيه": "أَلْغِيهْ",
    "ألغيها": "أَلْغِيهَا",
    "الغيها": "أَلْغِيهَا",
    "تحب": "تِحِبْ",
    "محتاج": "مِحْتَاجْ",
    "محتاجة": "مِحْتَاجَا",
    "جهزت": "جَهِّزْتْ",
    "هيوصل": "هَيُوصَلْ",
    "هتوصل": "هَتُوصَلْ",
    "أمرك": "أَمْرَكْ",
    "بك": "بِكْ",
    "فندم": "فَنْدِمْ",
    "إيميل": "إِيمِيلْ",
    "ايميل": "إِيمِيلْ",
    "تيليجرام": "تِيلِيجْرَامْ",
    "تليجرام": "تِيلِيجْرَامْ",
}
_ARABIC_CHAR = r"\u0620-\u065F\u066E-\u06D3\u06FA-\u06FF"
_EGYPTIAN_WORD_RE = re.compile(
    rf"(?<![{_ARABIC_CHAR}])("
    + "|".join(re.escape(w) for w in sorted(_EGYPTIAN_PRONUNCIATION_MAP, key=len, reverse=True))
    + rf")(?![{_ARABIC_CHAR}])"
)

# Optional eager imports to avoid first-request cold-start import latency.
try:
    import edge_tts as _edge_tts_mod
except ImportError:  # pragma: no cover - optional in stdlib-only test runs
    _edge_tts_mod = None

try:
    import aiohttp as _aiohttp_mod
except ImportError:  # pragma: no cover
    _aiohttp_mod = None

try:
    import httpx as _httpx_mod
except ImportError:  # pragma: no cover
    _httpx_mod = None


class _AudioLRUCache:
    """Thread-safe/event-loop-safe in-memory LRU cache for short synthesized MP3 audio."""

    def __init__(self, max_entries: int = 128, max_entry_bytes: int = 256 * 1024):
        self._max_entries = max_entries
        self._max_entry_bytes = max_entry_bytes
        self._store: OrderedDict[tuple[str, str, str, str], bytes] = OrderedDict()

    def get(self, key: tuple[str, str, str, str]) -> bytes | None:
        data = self._store.get(key)
        if data is not None:
            self._store.move_to_end(key)
        return data

    def put(self, key: tuple[str, str, str, str], data: bytes) -> None:
        if not data or len(data) > self._max_entry_bytes:
            return
        self._store[key] = data
        self._store.move_to_end(key)
        while len(self._store) > self._max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)


_AUDIO_CACHE = _AudioLRUCache()

# Shared persistent clients/connectors (scoped by running event loop to avoid cross-loop errors).
_EDGE_CONNECTORS: dict[int, object] = {}
_AZURE_CLIENTS: dict[int, object] = {}
_SSL_CONTEXT: ssl.SSLContext | None = None
_EDGE_INIT_PARAMS: frozenset[str] | None = None


def clear_audio_cache() -> None:
    """Clear the in-memory TTS audio cache."""
    _AUDIO_CACHE.clear()


def normalize_egyptian_pronunciation(text: str) -> str:
    """Add targeted Egyptian Arabic diacritics to common unvocalized colloquial words."""
    if not text:
        return text
    return _EGYPTIAN_WORD_RE.sub(lambda m: _EGYPTIAN_PRONUNCIATION_MAP[m.group(1)], text)


def clean_text_for_speech(text: str, *, egyptian_diacritics: bool = True) -> str:
    """Strip Markdown, URLs, emojis, and control characters so TTS speaks naturally."""
    if not isinstance(text, str):
        raise ValueError("Speech text must be nonempty.")
    cleaned = _CODE_FENCE_RE.sub(" ", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _MD_BULLET_RE.sub("", cleaned)
    cleaned = _MD_EMPHASIS_RE.sub("", cleaned)
    cleaned = _EMOJI_RE.sub(" ", cleaned)
    cleaned = _CONTROL_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if egyptian_diacritics and cleaned:
        cleaned = normalize_egyptian_pronunciation(cleaned)
    return cleaned


def split_into_clauses(
    text: str,
    *,
    first_min_chars: int = 16,
    first_max_chars: int = 55,
    min_chars: int = 35,
    max_chars: int = 140,
) -> list[str]:
    """Split text into speakable clauses with an extra-short first clause for low TTFB."""
    cleaned = clean_text_for_speech(text)
    if not cleaned:
        return []

    clauses: list[str] = []
    current = ""
    parts = _CLAUSE_BOUNDARY_RE.split(cleaned)

    def _limits() -> tuple[int, int]:
        return (first_min_chars, first_max_chars) if not clauses else (min_chars, max_chars)

    def _flush_oversized(buf: str) -> str:
        _, hi = _limits()
        while len(buf) >= hi:
            cut = buf.rfind(" ", 0, hi + 1)
            if cut <= 0:
                cut = hi
            piece = buf[:cut].strip()
            if piece:
                clauses.append(piece)
            buf = buf[cut:].strip()
            _, hi = _limits()
        return buf

    for part in parts:
        if not part:
            continue
        is_punct = bool(_CLAUSE_BOUNDARY_RE.fullmatch(part))
        if is_punct:
            current = f"{current}{part}".strip()
            lo, _ = _limits()
            if len(current) >= lo:
                clauses.append(current)
                current = ""
        else:
            candidate = f"{current} {part}".strip() if current else part.strip()
            current = _flush_oversized(candidate)

    if current.strip():
        clauses.append(current.strip())
    return clauses


async def iter_speech_clauses(
    text_stream: AsyncIterator[str],
    *,
    first_min_chars: int = 16,
    first_max_chars: int = 55,
    min_chars: int = 35,
    max_chars: int = 140,
) -> AsyncIterator[str]:
    """Incrementally convert an async LLM token stream into low-latency speakable clauses."""
    buffer = ""
    emitted = 0

    def _pop_ready(buf: str) -> tuple[str | None, str]:
        lo = first_min_chars if emitted == 0 else min_chars
        hi = first_max_chars if emitted == 0 else max_chars

        # Flush early at any clause punctuation once we have enough characters.
        for match in _CLAUSE_BOUNDARY_RE.finditer(buf):
            end = match.end()
            candidate = clean_text_for_speech(buf[:end])
            if len(candidate) >= lo:
                return candidate, buf[end:]

        # Otherwise flush at a word boundary if the buffer is long enough.
        if len(buf) >= hi:
            cut = buf.rfind(" ", 0, hi + 1)
            if cut > 0:
                candidate = clean_text_for_speech(buf[:cut])
                if candidate:
                    return candidate, buf[cut:]
        return None, buf

    async for token in text_stream:
        if not token:
            continue
        buffer += token
        while True:
            clause, buffer = _pop_ready(buffer)
            if clause is None:
                break
            emitted += 1
            yield clause

    tail = clean_text_for_speech(buffer)
    if tail:
        yield tail


def _validate_voice_and_prosody(voice: str, rate: str, pitch: str) -> str:
    if not isinstance(voice, str) or voice not in VOICES:
        raise ValueError("Voice must be female or male.")
    if not isinstance(rate, str) or not _RATE_RE.fullmatch(rate):
        raise ValueError("Rate must look like '+0%', '+10%', or '-5%'.")
    if not isinstance(pitch, str) or not _PITCH_RE.fullmatch(pitch):
        raise ValueError("Pitch must look like '+0Hz' or '-2Hz'.")
    return VOICES[voice]


def _get_ssl_context() -> ssl.SSLContext:
    global _SSL_CONTEXT
    if _SSL_CONTEXT is None:
        _SSL_CONTEXT = ssl.create_default_context()
    return _SSL_CONTEXT


def _get_edge_connector():
    if _aiohttp_mod is None:
        return None
    loop = asyncio.get_running_loop()
    loop_id = id(loop)
    connector = _EDGE_CONNECTORS.get(loop_id)
    if connector is None or getattr(connector, "closed", False):
        class _SharedTCPConnector(_aiohttp_mod.TCPConnector):
            """Keep DNS cache warm even though edge_tts's ClientSession calls close()."""

            async def close(self):
                return None

            async def force_close(self):
                await super().close()

        connector = _SharedTCPConnector(
            limit=16,
            ttl_dns_cache=300,
            force_close=True,
            ssl=_get_ssl_context(),
        )
        _EDGE_CONNECTORS[loop_id] = connector
    return connector


def _get_azure_client():
    if _httpx_mod is None:
        return None
    loop = asyncio.get_running_loop()
    loop_id = id(loop)
    client = _AZURE_CLIENTS.get(loop_id)
    if client is None or getattr(client, "is_closed", False):
        client = _httpx_mod.AsyncClient(
            timeout=_httpx_mod.Timeout(connect=5.0, read=12.0, write=5.0, pool=5.0),
            limits=_httpx_mod.Limits(max_connections=16, max_keepalive_connections=8, keepalive_expiry=60.0),
            http2=False,
        )
        _AZURE_CLIENTS[loop_id] = client
    return client


def _azure_configured() -> tuple[str, str] | None:
    key = os.environ.get("AZURE_SPEECH_KEY", "").strip()
    region = os.environ.get("AZURE_SPEECH_REGION", "").strip()
    if key and region:
        return key, region
    return None


def _strip_id3v2(chunk: bytes) -> bytes:
    """Strip an optional leading ID3v2 header so concatenated MP3 clauses play seamlessly."""
    if len(chunk) >= 10 and chunk[:3] == b"ID3":
        size = (
            ((chunk[6] & 0x7F) << 21)
            | ((chunk[7] & 0x7F) << 14)
            | ((chunk[8] & 0x7F) << 7)
            | (chunk[9] & 0x7F)
        )
        header_len = 10 + size
        if header_len < len(chunk):
            return chunk[header_len:]
    return chunk


async def _stream_azure_mp3(
    text: str,
    voice_name: str,
    *,
    rate: str = "+0%",
    pitch: str = "+0Hz",
    timeout_seconds: float = 12.0,
) -> AsyncIterator[bytes]:
    config = _azure_configured()
    if config is None:
        raise RuntimeError("Azure Speech credentials are not configured.")
    client = _get_azure_client()
    if client is None:
        raise RuntimeError("httpx is required for Azure Speech streaming.")

    key, region = config
    url = f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1"
    ssml = (
        "<speak version='1.0' xml:lang='ar-EG'>"
        f"<voice xml:lang='ar-EG' name='{voice_name}'>"
        f"<prosody rate='{rate}' pitch='{pitch}'>{xml_escape(text)}</prosody>"
        "</voice></speak>"
    )
    headers = {
        "Ocp-Apim-Subscription-Key": key,
        "Content-Type": "application/ssml+xml",
        "X-Microsoft-OutputFormat": "audio-24khz-48kbitrate-mono-mp3",
        "User-Agent": "arabic-voice-agent",
    }

    received_audio = False
    async with asyncio.timeout(timeout_seconds):
        async with client.stream("POST", url, headers=headers, content=ssml.encode("utf-8")) as response:
            if response.status_code != 200:
                body = (await response.aread())[:200]
                raise RuntimeError(f"Azure Speech HTTP {response.status_code}: {body!r}")
            async for chunk in response.aiter_bytes(chunk_size=4096):
                if chunk:
                    received_audio = True
                    yield chunk
    if not received_audio:
        raise RuntimeError("Azure Speech returned no audio.")


def _build_edge_communicator(
    communicator,
    text: str,
    voice_name: str,
    *,
    rate: str,
    pitch: str,
    timeout_seconds: float,
    is_default_edge: bool,
):
    global _EDGE_INIT_PARAMS
    if not is_default_edge:
        if rate == "+0%" and pitch == "+0Hz":
            return communicator(text, voice_name)
        return communicator(text, voice_name, rate=rate, pitch=pitch)

    if _EDGE_INIT_PARAMS is None:
        try:
            _EDGE_INIT_PARAMS = frozenset(inspect.signature(communicator.__init__).parameters)
        except (TypeError, ValueError):
            _EDGE_INIT_PARAMS = frozenset()

    kwargs: dict[str, object] = {}
    if rate != "+0%" and "rate" in _EDGE_INIT_PARAMS:
        kwargs["rate"] = rate
    if pitch != "+0Hz" and "pitch" in _EDGE_INIT_PARAMS:
        kwargs["pitch"] = pitch
    if "connect_timeout" in _EDGE_INIT_PARAMS:
        kwargs["connect_timeout"] = max(1, int(min(timeout_seconds, 8)))
    if "receive_timeout" in _EDGE_INIT_PARAMS:
        kwargs["receive_timeout"] = max(1, int(timeout_seconds))
    return communicator(text, voice_name, **kwargs)


async def _stream_edge_mp3(
    text: str,
    voice_name: str,
    *,
    rate: str = "+0%",
    pitch: str = "+0Hz",
    timeout_seconds: float = 12.0,
    communicator=None,
) -> AsyncIterator[bytes]:
    is_default_edge = communicator is None
    if communicator is None:
        if _edge_tts_mod is not None:
            communicator = _edge_tts_mod.Communicate
        else:
            from edge_tts import Communicate

            communicator = Communicate

    attempts = 2 if is_default_edge else 1
    for attempt in range(attempts):
        instance = _build_edge_communicator(
            communicator,
            text,
            voice_name,
            rate=rate,
            pitch=pitch,
            timeout_seconds=timeout_seconds,
            is_default_edge=is_default_edge,
        )

        received_audio = False
        try:
            async with aclosing(instance.stream()) as events:
                while True:
                    try:
                        event = await asyncio.wait_for(anext(events), timeout=timeout_seconds)
                    except StopAsyncIteration:
                        break
                    if event.get("type") == "audio" and event.get("data"):
                        received_audio = True
                        yield event["data"]
            if received_audio:
                return
            raise RuntimeError("Edge TTS returned no audio.")
        except Exception as exc:
            if received_audio or attempt + 1 >= attempts:
                raise
            logger.warning("Edge TTS transient error before first byte (%s); retrying once.", exc)


async def stream_mp3(
    text: str,
    voice: str = "female",
    *,
    rate: str = "+0%",
    pitch: str = "+0Hz",
    provider: Provider = "auto",
    timeout_seconds: float = 12.0,
    use_cache: bool = True,
    clean_text: bool = True,
    communicator=None,
) -> AsyncIterator[bytes]:
    """Yield nonempty MP3 fragments in transport order. Close on disconnect."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Speech text must be nonempty.")
    voice_name = _validate_voice_and_prosody(voice, rate, pitch)
    if provider not in ("auto", "azure", "edge"):
        raise ValueError("Provider must be 'auto', 'azure', or 'edge'.")

    prepared_text = clean_text_for_speech(text) if clean_text else text.strip()
    if not prepared_text:
        raise ValueError("Speech text must be nonempty.")

    cache_enabled = use_cache and communicator is None
    cache_key = (voice_name, rate, pitch, prepared_text)
    if cache_enabled:
        cached = _AUDIO_CACHE.get(cache_key)
        if cached is not None:
            yield cached
            return

    chunks_for_cache: list[bytes] = []

    use_azure = (
        communicator is None
        and (provider == "azure" or (provider == "auto" and _azure_configured() is not None))
    )

    if use_azure:
        emitted = False
        try:
            async with aclosing(
                _stream_azure_mp3(
                    prepared_text,
                    voice_name,
                    rate=rate,
                    pitch=pitch,
                    timeout_seconds=timeout_seconds,
                )
            ) as azure_stream:
                async for chunk in azure_stream:
                    emitted = True
                    if cache_enabled:
                        chunks_for_cache.append(chunk)
                    yield chunk
            if cache_enabled and chunks_for_cache:
                _AUDIO_CACHE.put(cache_key, b"".join(chunks_for_cache))
            return
        except Exception as exc:
            if provider == "azure" or emitted:
                raise
            logger.warning("Azure Speech failed before first byte (%s); falling back to Edge TTS.", exc)

    async with aclosing(
        _stream_edge_mp3(
            prepared_text,
            voice_name,
            rate=rate,
            pitch=pitch,
            timeout_seconds=timeout_seconds,
            communicator=communicator,
        )
    ) as edge_stream:
        async for chunk in edge_stream:
            if cache_enabled:
                chunks_for_cache.append(chunk)
            yield chunk

    if cache_enabled and chunks_for_cache:
        _AUDIO_CACHE.put(cache_key, b"".join(chunks_for_cache))


async def _stream_clause_iterator(
    clauses: AsyncIterator[str],
    voice: str,
    *,
    rate: str,
    pitch: str,
    provider: Provider,
    timeout_seconds: float,
    use_cache: bool,
    prefetch_clauses: int,
    communicator,
) -> AsyncIterator[bytes]:
    _validate_voice_and_prosody(voice, rate, pitch)
    clause_queue: asyncio.Queue[asyncio.Queue[bytes | Exception | None] | None] = asyncio.Queue(
        maxsize=max(1, prefetch_clauses)
    )
    active_tasks: set[asyncio.Task] = set()

    async def _synthesize_clause(clause: str, out_q: asyncio.Queue[bytes | Exception | None]) -> None:
        try:
            async with aclosing(
                stream_mp3(
                    clause,
                    voice,
                    rate=rate,
                    pitch=pitch,
                    provider=provider,
                    timeout_seconds=timeout_seconds,
                    use_cache=use_cache,
                    clean_text=False,
                    communicator=communicator,
                )
            ) as audio:
                async for chunk in audio:
                    await out_q.put(chunk)
        except Exception as exc:
            await out_q.put(exc)
        finally:
            await out_q.put(None)

    async def _producer() -> None:
        try:
            async with aclosing(clauses) as source:
                async for clause in source:
                    if not clause:
                        continue
                    out_q: asyncio.Queue[bytes | Exception | None] = asyncio.Queue()
                    task = asyncio.create_task(_synthesize_clause(clause, out_q))
                    active_tasks.add(task)
                    task.add_done_callback(active_tasks.discard)
                    await clause_queue.put(out_q)
        except Exception as exc:
            err_q: asyncio.Queue[bytes | Exception | None] = asyncio.Queue()
            await err_q.put(exc)
            await err_q.put(None)
            await clause_queue.put(err_q)
        finally:
            await clause_queue.put(None)

    producer_task = asyncio.create_task(_producer())
    received_any = False
    clause_index = 0
    try:
        while True:
            out_q = await clause_queue.get()
            if out_q is None:
                break
            first_of_clause = True
            while True:
                item = await out_q.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                chunk = _strip_id3v2(item) if (clause_index > 0 and first_of_clause) else item
                first_of_clause = False
                if chunk:
                    received_any = True
                    yield chunk
            clause_index += 1
        if not received_any:
            raise ValueError("Speech text stream produced no speakable text.")
    finally:
        producer_task.cancel()
        for task in list(active_tasks):
            task.cancel()
        await asyncio.gather(producer_task, *active_tasks, return_exceptions=True)


async def stream_mp3_from_text_stream(
    text_stream: AsyncIterator[str],
    voice: str = "female",
    *,
    rate: str = "+0%",
    pitch: str = "+0Hz",
    provider: Provider = "auto",
    timeout_seconds: float = 12.0,
    use_cache: bool = True,
    prefetch_clauses: int = 1,
    communicator=None,
) -> AsyncIterator[bytes]:
    """Pipeline an async LLM token stream into continuous MP3 bytes with clause prefetching.

    Clause 1 starts synthesizing as soon as the first short phrase arrives from the LLM,
    while subsequent clauses synthesize concurrently in the background to eliminate gaps.
    """
    async with aclosing(
        _stream_clause_iterator(
            iter_speech_clauses(text_stream),
            voice,
            rate=rate,
            pitch=pitch,
            provider=provider,
            timeout_seconds=timeout_seconds,
            use_cache=use_cache,
            prefetch_clauses=prefetch_clauses,
            communicator=communicator,
        )
    ) as audio:
        async for chunk in audio:
            yield chunk


async def stream_mp3_pipelined(
    text: str,
    voice: str = "female",
    *,
    rate: str = "+0%",
    pitch: str = "+0Hz",
    provider: Provider = "auto",
    timeout_seconds: float = 12.0,
    use_cache: bool = True,
    prefetch_clauses: int = 1,
    communicator=None,
) -> AsyncIterator[bytes]:
    """Split a full response into clauses and pipeline synthesis for faster first audio."""
    clauses = split_into_clauses(text)
    if not clauses:
        raise ValueError("Speech text must be nonempty.")
    if len(clauses) == 1:
        async with aclosing(
            stream_mp3(
                clauses[0],
                voice,
                rate=rate,
                pitch=pitch,
                provider=provider,
                timeout_seconds=timeout_seconds,
                use_cache=use_cache,
                clean_text=False,
                communicator=communicator,
            )
        ) as audio:
            async for chunk in audio:
                yield chunk
        return

    async def _feed() -> AsyncIterator[str]:
        for clause in clauses:
            yield clause

    async with aclosing(
        _stream_clause_iterator(
            _feed(),
            voice,
            rate=rate,
            pitch=pitch,
            provider=provider,
            timeout_seconds=timeout_seconds,
            use_cache=use_cache,
            prefetch_clauses=prefetch_clauses,
            communicator=communicator,
        )
    ) as audio:
        async for chunk in audio:
            yield chunk


async def warmup(
    voices: Iterable[str] = ("female", "male"),
    *,
    phrases: Iterable[str] = DEFAULT_WARMUP_PHRASES,
    rate: str = "+0%",
    pitch: str = "+0Hz",
    provider: Provider = "auto",
    timeout_seconds: float = 12.0,
) -> dict[str, int]:
    """Warm up SSL/TLS connections and pre-cache common Egyptian Arabic phrases at app startup."""
    _get_ssl_context()
    cached_count = 0
    failed_count = 0

    async def _warm_one(phrase: str, voice: str) -> None:
        nonlocal cached_count, failed_count
        try:
            async with aclosing(
                stream_mp3(
                    phrase,
                    voice,
                    rate=rate,
                    pitch=pitch,
                    provider=provider,
                    timeout_seconds=timeout_seconds,
                    use_cache=True,
                )
            ) as audio:
                async for _ in audio:
                    pass
            cached_count += 1
        except Exception as exc:
            failed_count += 1
            logger.warning("TTS warmup failed for voice=%s: %s", voice, exc)

    tasks = [_warm_one(phrase, voice) for voice in voices for phrase in phrases]
    if tasks:
        await asyncio.gather(*tasks)
    return {"cached": cached_count, "failed": failed_count}


async def aclose_tts() -> None:
    """Close any persistent HTTP/TCP connections owned by the TTS module on shutdown."""
    loop_id = id(asyncio.get_running_loop())
    connector = _EDGE_CONNECTORS.pop(loop_id, None)
    if connector is not None and not getattr(connector, "closed", True):
        if hasattr(connector, "force_close"):
            await connector.force_close()
        else:
            await connector.close()
    client = _AZURE_CLIENTS.pop(loop_id, None)
    if client is not None and not getattr(client, "is_closed", True):
        await client.aclose()
