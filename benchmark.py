"""Latency benchmark for the AI AGENT ONLY (real LLM calls). It does NOT include STT or TTS.

Usage:
    python benchmark.py --runs 20                                  # model from .env
    python benchmark.py --runs 20 --no-faq                         # measure the LLM itself (FAQ fast path off)
    python benchmark.py --runs 20 --no-faq --models openai/gpt-oss-20b,llama-3.1-8b-instant,llama-3.3-70b-versatile

Rules:
* Every request uses a fresh session, so history length does not distort the result.
* The first request of each model is COLD (includes opening the HTTPS connection); the rest are WARM.
* Responses that came from the FAQ fast path are reported separately (they never call the LLM).
* Fallback responses (API error, empty reply) count as FAILED and are excluded from the statistics.
* Free-tier limits are low (gpt-oss-20b: 8K tokens/min), so use --pause to avoid HTTP 429 errors.
"""
import argparse
import asyncio
import math
import statistics
import uuid

import config
from agent import VoiceAgent

PROMPTS = [
    "السلام عليكم، مواعيد خدمة العملاء إيه؟",
    "الباقة المتوسطة بكام في الشهر؟",
    "النت عندي بطيء أوي من إمبارح، أعمل إيه؟",
    "ازاي أدفع الفاتورة؟",
    "عايز أنقل الخط على شقتي الجديدة",
    "إيه الخدمات اللي بتقدموها؟",
    "عايز أكلم حد من خدمة العملاء",
    "عندكم فرع في لندن؟",
    "الفاتورة بتتحسب إمتى؟",
    "أنا زعلان جداً، الفني ماجاش في الميعاد",
]


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def summarize(name: str, values: list[float], budget: float | None = None) -> None:
    if not values:
        print(f"  {name}: no successful samples")
        return
    line = (f"  {name}: n={len(values)} mean={statistics.mean(values):.2f}s p50={statistics.median(values):.2f}s "
            f"p95={percentile(values, 95):.2f}s min={min(values):.2f}s max={max(values):.2f}s")
    if budget is not None:
        line += f" | within {budget:.1f}s: {sum(v <= budget for v in values) / len(values) * 100:.0f}%"
    print(line)


async def run_model(model: str, runs: int, budget: float, pause: float) -> None:
    config.LLM_MODEL = model
    agent = VoiceAgent()  # new agent = new client = a real cold start
    print(f"\n=== Model: {model} | reasoning_effort={config.REASONING_EFFORT} | runs={runs} | FAQ fast path={config.FAQ_FAST_PATH} ===")
    llm_rows, faq_rows, failures = [], [], []
    for i in range(runs):
        text = PROMPTS[i % len(PROMPTS)]
        result = await agent.respond(f"bench-{uuid.uuid4().hex[:8]}", text)
        m, label = result["metrics"], ("COLD" if i == 0 else "warm")
        if result["source"] not in ("llm", "faq") or m.get("first_chunk_s") is None:
            failures.append((i + 1, text, result["error"] or "no speech"))
            print(f"#{i + 1:02d} {label} FAILED/FALLBACK ({result['error']}) | {text}")
            continue
        row = {"cold": i == 0, **m}
        (faq_rows if result["source"] == "faq" else llm_rows).append(row)
        print(f"#{i + 1:02d} {label} [{result['source']}] event={m.get('first_event_s', float('nan')):.2f}s "
              f"token={m.get('first_token_s', float('nan')):.2f}s chunk={m['first_chunk_s']:.2f}s "
              f"total={m['total_s']:.2f}s reasoning_chars={m.get('reasoning_chars', '-')} | {text}")
        await asyncio.sleep(pause)

    print("--- Summary (agent only; no STT/TTS/client network) ---")
    for rows, name in ((llm_rows, "LLM"), (faq_rows, "FAQ fast path")):
        cold = [r for r in rows if r["cold"]]
        warm = [r for r in rows if not r["cold"]]
        if cold:
            print(f"  {name} COLD: first_chunk={cold[0]['first_chunk_s']:.2f}s total={cold[0]['total_s']:.2f}s")
        summarize(f"{name} WARM first token", [r["first_token_s"] for r in warm if "first_token_s" in r])
        summarize(f"{name} WARM first chunk", [r["first_chunk_s"] for r in warm], budget)
        summarize(f"{name} WARM total", [r["total_s"] for r in warm])
    print(f"  Failed/fallback requests: {len(failures)}")
    for number, text, reason in failures:
        print(f"    #{number}: {reason} | {text}")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--budget", type=float, default=config.LATENCY_BUDGET_SECONDS,
                        help="agent budget (seconds) for the first speakable chunk")
    parser.add_argument("--models", default=config.LLM_MODEL, help="comma-separated Groq model ids")
    parser.add_argument("--no-faq", action="store_true", help="disable the FAQ fast path to measure the LLM")
    parser.add_argument("--pause", type=float, default=1.0, help="seconds between requests (rate limits)")
    args = parser.parse_args()
    if args.no_faq:
        config.FAQ_FAST_PATH = False
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        await run_model(model, args.runs, args.budget, args.pause)
    print("\nReminder: the 3 s requirement is END-TO-END (end of speech -> start of audio playback).")


if __name__ == "__main__":
    asyncio.run(main())
