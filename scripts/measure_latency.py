"""Measure streaming latency: time from question to first visible text, and total time.

Runs the same steps as the web UI (prepare, then backend.stream) on the first N
answerable questions, after one warm-up question that is not counted.

    python scripts/measure_latency.py --n 12
"""
import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supportbot.pipeline import Answer, SupportBot  # noqa: E402


def run(bot: SupportBot, question: str) -> dict | None:
    t0 = time.perf_counter()
    prep = bot.prepare(question, [])
    if isinstance(prep, Answer):
        return None
    t_ret = time.perf_counter() - t0
    first, pieces = None, []
    for piece in bot.backend.stream(bot.messages(prep, [])):
        if first is None and piece.strip():
            first = time.perf_counter() - t0
        pieces.append(piece)
    total = time.perf_counter() - t0
    tokens = len(bot.backend.tok("".join(pieces))["input_ids"])
    return {"question": question, "retrieval_s": t_ret, "first_text_s": first, "total_s": total, "tokens": tokens,
            "tokens_per_s_after_first": (tokens - 1) / (total - first)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    n = ap.parse_args().n
    qs = [json.loads(x) for x in open(ROOT / "eval/questions.jsonl", encoding="utf-8") if x.strip()]
    qs = [q["question"] for q in qs if q["category"] == "answerable"]
    bot = SupportBot(backend="hf")
    run(bot, qs[-1])  # warm-up: model loading and first CUDA call
    rows = [r for q in qs[:n] if (r := run(bot, q))]
    summary = {"n": len(rows)}
    for key in ("retrieval_s", "first_text_s", "total_s", "tokens_per_s_after_first"):
        v = [r[key] for r in rows]
        summary[key] = {"median": round(st.median(v), 2), "min": round(min(v), 2), "max": round(max(v), 2)}
    (ROOT / "eval/results/latency.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
