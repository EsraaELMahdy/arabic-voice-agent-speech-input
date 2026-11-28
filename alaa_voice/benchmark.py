"""Measure cold, warmed, pipelined, and cached TTS latency for both Egyptian Arabic voices."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import aclosing
import json
from math import ceil
from statistics import median
from time import perf_counter

from .tts import (
    VOICES,
    aclose_tts,
    clear_audio_cache,
    stream_mp3,
    stream_mp3_pipelined,
    warmup,
)

SAMPLE = "أهلاً بيك، أنا المساعد الشخصي بتاعك، أقدر أساعدك إزاي النهارده؟"


async def measure(text, voice, *, stream=stream_mp3, clock=perf_counter):
    start = clock()
    first = None
    size = 0
    async with aclosing(stream(text, voice)) as audio:
        async for chunk in audio:
            if not chunk:
                continue
            if first is None:
                first = clock() - start
            size += len(chunk)
    if first is None:
        raise RuntimeError("No audio received.")
    return {
        "first_chunk_ms": round(first * 1000, 2),
        "total_ms": round((clock() - start) * 1000, 2),
        "bytes": size,
    }


async def benchmark(
    text: str,
    runs: int,
    *,
    provider: str = "auto",
    rate: str = "+0%",
    pipelined: bool = False,
    do_warmup: bool = True,
):
    results = {}
    stream_fn = stream_mp3_pipelined if pipelined else stream_mp3
    try:
        warmup_info = None
        if do_warmup:
            t0 = perf_counter()
            warmup_info = await warmup(
                voices=tuple(VOICES.keys()),
                phrases=("أهلاً بيك!",),
                rate=rate,
                provider=provider,
            )
            warmup_info["elapsed_ms"] = round((perf_counter() - t0) * 1000, 2)

        for voice, name in VOICES.items():
            samples, failures = [], []
            for run in range(1, runs + 1):
                clear_audio_cache()
                try:
                    async def _uncached_stream(t, v):
                        async with aclosing(
                            stream_fn(t, v, rate=rate, provider=provider, use_cache=False)
                        ) as audio:
                            async for chunk in audio:
                                yield chunk

                    sample = await asyncio.wait_for(
                        measure(text, voice, stream=_uncached_stream), timeout=45
                    )
                    samples.append({"run": run, **sample})
                except Exception as exc:
                    failures.append({"run": run, "error": f"{type(exc).__name__}: {exc}"})

            # Also measure cached hit latency on the exact same sentence (first fill then cached read).
            cache_hit_ms = None
            if not failures:
                try:
                    async with aclosing(
                        stream_mp3(text, voice, rate=rate, provider=provider, use_cache=True)
                    ) as fill_audio:
                        async for _ in fill_audio:
                            pass
                    async def _cached_stream(t, v):
                        async with aclosing(
                            stream_mp3(t, v, rate=rate, provider=provider, use_cache=True)
                        ) as audio:
                            async for chunk in audio:
                                yield chunk

                    cached_sample = await measure(text, voice, stream=_cached_stream)
                    cache_hit_ms = cached_sample["first_chunk_ms"]
                except Exception:
                    cache_hit_ms = None

            summary = {}
            if samples:
                for field in ("first_chunk_ms", "total_ms"):
                    values = sorted(sample[field] for sample in samples)
                    summary[field] = {
                        "median": round(median(values), 2),
                        "p95_nearest_rank": values[ceil(0.95 * len(values)) - 1],
                    }
            results[voice] = {
                "voice": name,
                "samples": samples,
                "failures": failures,
                "summary": summary,
                "cache_hit_ms": cache_hit_ms,
            }
        return {
            "mode": f"live_{provider}_{'pipelined' if pipelined else 'single'}",
            "provider": provider,
            "rate": rate,
            "warmed_up": do_warmup,
            "warmup": warmup_info,
            "text": text,
            "runs_per_voice": runs,
            "voices": results,
        }
    finally:
        await aclose_tts()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default=SAMPLE)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--provider", choices=("auto", "azure", "edge"), default="auto")
    parser.add_argument("--rate", default="+0%")
    parser.add_argument("--pipelined", action="store_true", help="Benchmark clause-pipelined streaming.")
    parser.add_argument("--no-warmup", action="store_true", help="Skip startup connection warmup.")
    args = parser.parse_args()
    if args.runs < 1 or not args.text.strip():
        parser.error("Provide nonempty text and at least one run per voice.")
    report = asyncio.run(
        benchmark(
            args.text,
            args.runs,
            provider=args.provider,
            rate=args.rate,
            pipelined=args.pipelined,
            do_warmup=not args.no_warmup,
        )
    )
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return int(any(voice["failures"] for voice in report["voices"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
