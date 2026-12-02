"""Evaluate SupportBot on eval/questions.jsonl.

1. Retrieval ablation: dense vs BM25 vs hybrid (RRF) vs hybrid + cross-encoder re-ranking
   (Hit@1, Hit@k, MRR@10, latency) on answerable and follow-up questions.
2. Confidence calibration: top re-ranker probability per category, and the trade-off
   between answering in-scope questions and rejecting out-of-scope ones.
3. End-to-end (--llm): answer rate, abstention, keyword accuracy, citations, latency.

    python scripts/evaluate.py            # retrieval + calibration only (fast)
    python scripts/evaluate.py --llm      # also runs the LLM on every question
"""
import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from supportbot.config import load_config  # noqa: E402
from supportbot.pipeline import SupportBot, contextualize  # noqa: E402
from supportbot.retriever import MODES, Retriever  # noqa: E402

OUT = ROOT / "eval" / "results"


def load_questions() -> list[dict]:
    with open(ROOT / "eval/questions.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def history_of(q: dict) -> list[dict]:
    hist = []
    for h in q.get("history", []):
        hist += [{"role": "user", "content": h}, {"role": "assistant", "content": "..."}]
    return hist


def retrieval_eval(ret: Retriever, qs: list[dict], k: int) -> dict:
    """Strict labels = pages written down before running anything (expected_sources).
    Judged labels = strict + pages judged relevant among the pooled top-1 results of every
    configuration (relevant_sources), mostly from page ids and section titles."""
    targets = [q for q in qs if q["expected_sources"]]
    res = {}
    for mode in MODES:
        m = {"strict": {"h1": [], "hk": [], "rr": []}, "judged": {"h1": [], "hk": [], "rr": []}}
        lat, top1 = [], {}
        for q in targets:
            query = contextualize(q["question"], history_of(q))
            t0 = time.perf_counter()
            hits = ret.search(query, mode=mode, k=10)
            lat.append((time.perf_counter() - t0) * 1000)
            top1[q["id"]] = hits[0].chunk["id"] if hits else None
            for label, gold in (("strict", set(q["expected_sources"])),
                                ("judged", set(q["expected_sources"]) | set(q.get("relevant_sources", [])))):
                ranks = [i for i, h in enumerate(hits, 1) if h.chunk["source"] in gold]
                first = ranks[0] if ranks else None
                m[label]["h1"].append(first == 1)
                m[label]["hk"].append(first is not None and first <= k)
                m[label]["rr"].append(1 / first if first else 0.0)
        res[mode] = {"latency_ms": st.median(lat), "n": len(targets), "top1": top1}
        for label in ("strict", "judged"):
            res[mode][label] = {"hit@1": st.mean(m[label]["h1"]), f"hit@{k}": st.mean(m[label]["hk"]),
                                "mrr@10": st.mean(m[label]["rr"])}
        s, j = res[mode]["strict"], res[mode]["judged"]
        print(f"  {mode:14s} strict hit@1={s['hit@1']:.2f} hit@{k}={s[f'hit@{k}']:.2f} MRR={s['mrr@10']:.2f} | "
              f"judged hit@1={j['hit@1']:.2f} MRR={j['mrr@10']:.2f} | {res[mode]['latency_ms']:.0f} ms")
    return res


def calibration(ret: Retriever, qs: list[dict]) -> dict:
    top = {}
    k = load_config()["retrieval"]["final_k"]
    for q in qs:  # same confidence definition as the pipeline
        hits = ret.search(contextualize(q["question"], history_of(q)), mode="final", k=k)
        top[q["id"]] = max((h.rerank_prob or 0.0) for h in hits) if hits else 0.0
    by_cat = {}
    for q in qs:
        by_cat.setdefault(q["category"], []).append(top[q["id"]])
    in_scope = [top[q["id"]] for q in qs if q["category"] in ("answerable", "follow_up")]
    oos = [top[q["id"]] for q in qs if q["category"] == "out_of_scope"]
    sweep = []
    for t in [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50]:
        sweep.append({"threshold": t, "in_scope_answered": st.mean(p >= t for p in in_scope),
                      "out_of_scope_rejected": st.mean(p < t for p in oos)})
    return {"top_prob": top, "by_category": {c: sorted(v) for c, v in by_cat.items()}, "sweep": sweep}


def end_to_end(bot: SupportBot, qs: list[dict]) -> dict:
    rows = []
    for q in qs:
        ans = bot.answer(q["question"], history_of(q))
        text = ans.text.lower()
        rows.append({
            "id": q["id"], "category": q["category"], "question": q["question"],
            "answer": ans.text, "level": ans.level, "confidence": round(ans.confidence, 3),
            "escalate": ans.escalate, "cited": ans.cited,
            "cited_correct": any(ans.hits[n - 1].chunk["source"] in q["expected_sources"] + q.get("relevant_sources", [])
                                 for n in ans.cited),
            "keyword_hit": all(k.lower() in text for k in q["keywords"]) if q["keywords"] else None,
            "model_cited": ans.support.model_cited,
            "sentences": ans.support.sentences, "unsupported": ans.support.unsupported,
            "sources": [h.chunk["id"] for h in ans.hits],
            "retrieval_ms": ans.latency_ms["retrieval"], "generation_ms": ans.latency_ms["generation"]})
        print(f"  {q['id']} [{ans.level:6s} {ans.confidence:.2f}] {ans.text[:70].replace(chr(10), ' ')}")

    def rate(cat, cond):
        sel = [r for r in rows if r["category"] in cat]
        return round(st.mean(cond(r) for r in sel), 3) if sel else None

    ins = ("answerable", "follow_up")
    answered = [r for r in rows if r["category"] in ins and not r["escalate"]]
    summary = {
        "in_scope_answer_rate": rate(ins, lambda r: not r["escalate"]),
        "in_scope_keyword_accuracy": round(st.mean(bool(r["keyword_hit"]) for r in answered), 3) if answered else None,
        "in_scope_correct_citation_rate": round(st.mean(r["cited_correct"] for r in answered), 3) if answered else None,
        "in_scope_model_cited_rate": round(st.mean(r["model_cited"] for r in answered), 3) if answered else None,
        "in_scope_unsupported_sentence_share": round(sum(r["unsupported"] for r in answered)
                                                     / max(1, sum(r["sentences"] for r in answered)), 3),
        "ambiguous_escalation_rate": rate(("ambiguous",), lambda r: r["escalate"]),
        "out_of_scope_rejection_rate": rate(("out_of_scope",), lambda r: r["escalate"]),
        "overall_uncertain_rate": round(st.mean(r["level"] == "low" for r in rows), 3),
        "median_retrieval_ms": st.median(r["retrieval_ms"] for r in rows),
        "median_generation_ms": st.median(r["generation_ms"] for r in rows if r["generation_ms"]) if any(r["generation_ms"] for r in rows) else 0,
        "backend": bot.backend.name if any(r["generation_ms"] for r in rows) else "none",
    }
    return {"summary": summary, "rows": rows}


def plots(retr: dict, cal: dict, k: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    modes = list(retr)
    x = range(len(modes))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.27
    series = [("strict", "hit@1", "Hit@1 (strict)", "#9DB4DA"), ("judged", "hit@1", "Hit@1 (judged)", "#2F62AE"),
              ("judged", "mrr@10", "MRR@10 (judged)", "#E9A23B")]
    for j, (lab, m, name, color) in enumerate(series):
        vals = [retr[mo][lab][m] for mo in modes]
        bars = ax.bar([i + (j - 1) * w for i in x], vals, w, label=name, color=color)
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_xticks(list(x), modes)
    ax.set_ylim(0, 1.12)
    ax.set_title("Retrieval quality by configuration (32 in-scope questions)")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "retrieval_ablation.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = {"answerable": "#2F62AE", "follow_up": "#6C8FC7", "ambiguous": "#E9A23B", "out_of_scope": "#C0504D"}
    floor = 1e-5  # a log axis cannot show 0: probabilities below the floor are drawn at the floor
    for i, (cat, vals) in enumerate(cal["by_category"].items()):
        ax.scatter([max(v, floor) for v in vals], [i] * len(vals), s=40, alpha=0.75, color=colors.get(cat, "gray"))
    ax.set_yticks(range(len(cal["by_category"])), list(cal["by_category"]))
    thr = load_config()["confidence"]
    for t, lab in [(thr["low"], "low threshold"), (thr["high"], "high threshold")]:
        ax.axvline(t, ls="--", color="#4A5568", lw=1)
        ax.text(t, len(cal["by_category"]) - 0.4, f" {lab} ({t})", fontsize=8, color="#4A5568")
    ax.set_xscale("log")
    ax.set_xlim(floor / 2, 2)
    ax.set_xlabel("Top re-ranker probability (log scale; values ≤ 1e-5 drawn at 1e-5)")
    ax.set_title("Retrieval confidence by question category")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "confidence_by_category.png", dpi=160)
    plt.close(fig)


def write_markdown(retr, cal, e2e, k) -> None:
    lines = ["# Evaluation results", "", "## Retrieval ablation", "",
             "Strict = gold pages fixed before any run. Judged = strict + "
             "pages judged relevant among the pooled top-1 results of all configurations, mostly from page ids and section titles (no full reading of every passage, no second annotator)."
             " The same questions were used to choose the configuration and thresholds, so all scores are optimistic.", "",
             f"| Configuration | Hit@1 strict | Hit@{k} strict | MRR strict | Hit@1 judged | Hit@{k} judged | MRR judged | Median latency (ms) |",
             "|---|---|---|---|---|---|---|---|"]
    for m, r in retr.items():
        s, j = r["strict"], r["judged"]
        lines.append(f"| {m} | {s['hit@1']:.2f} | {s[f'hit@{k}']:.2f} | {s['mrr@10']:.2f} | "
                     f"{j['hit@1']:.2f} | {j[f'hit@{k}']:.2f} | {j['mrr@10']:.2f} | {r['latency_ms']:.0f} |")
    lines += ["", "## Confidence threshold sweep", "", "| Threshold | In-scope answered | Out-of-scope rejected |", "|---|---|---|"]
    for s in cal["sweep"]:
        lines.append(f"| {s['threshold']} | {s['in_scope_answered']:.2f} | {s['out_of_scope_rejected']:.2f} |")
    if e2e:
        lines += ["", "## End-to-end", ""] + [f"- **{k_}**: {v}" for k_, v in e2e["summary"].items()]
        lines += ["", "## Per-question results", "", "| id | category | level | conf. | escalate | keywords ok | answer (start) |", "|---|---|---|---|---|---|---|"]
        for r in e2e["rows"]:
            a = r["answer"][:80].replace("|", "/").replace("\n", " ")
            lines.append(f"| {r['id']} | {r['category']} | {r['level']} | {r['confidence']} | {r['escalate']} | {r['keyword_hit']} | {a} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="also run end-to-end answers")
    ap.add_argument("--backend", default=None)
    args = ap.parse_args()
    k = load_config()["retrieval"]["final_k"]
    qs = load_questions()
    ret = Retriever()
    print("Retrieval ablation:")
    retr = retrieval_eval(ret, qs, k)
    print("Confidence calibration...")
    cal = calibration(ret, qs)
    e2e = None
    if args.llm:
        print("End-to-end:")
        e2e = end_to_end(SupportBot(backend=args.backend, retriever=ret), qs)
        print(json.dumps(e2e["summary"], indent=2))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps({"retrieval": retr, "calibration": cal, "end_to_end": e2e},
                                                 indent=2, ensure_ascii=False), encoding="utf-8")
    plots(retr, cal, k)
    write_markdown(retr, cal, e2e, k)
    print(f"Results written to {OUT}")


if __name__ == "__main__":
    main()
