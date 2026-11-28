"""Command-line chat with SupportBot.

    python scripts/ask.py "How do I install transformers with pip?"
    python scripts/ask.py            # interactive mode (type 'exit' to quit)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from supportbot.logger import log_answer  # noqa: E402
from supportbot.pipeline import SupportBot  # noqa: E402


def show(ans) -> None:
    print(f"\n{ans.text}\n")
    print(f"[confidence: {ans.level} ({ans.confidence:.2f}) | backend: {ans.backend} | "
          f"retrieval {ans.latency_ms['retrieval']} ms, generation {ans.latency_ms['generation']} ms]")
    if ans.escalate:
        print("-> Not confident: this question should be escalated to a human expert.")
    for n, h in enumerate(ans.hits, 1):
        mark = "*" if n in ans.cited else " "
        print(f" {mark}[{n}] {h.rerank_prob:.2f}  {h.chunk['title']} > {h.chunk['section'] or '-'}  ({h.chunk['url']})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--backend", default=None, help="hf | anthropic | ollama | extractive")
    args = ap.parse_args()
    bot = SupportBot(backend=args.backend)
    if args.question:
        ans = bot.answer(" ".join(args.question))
        log_answer(ans, "cli")
        show(ans)
        return
    history = []
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit", ""}:
            break
        ans = bot.answer(q, history)
        log_answer(ans, "cli")
        show(ans)
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": ans.text}]


if __name__ == "__main__":
    main()
