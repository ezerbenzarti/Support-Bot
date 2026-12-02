# SupportBot: a RAG customer-support chatbot for Hugging Face Transformers

Master DSSD, NLP project 3 (*Chatbot de support client*), Dr Riadh Bouslimi.

SupportBot answers technical questions about the [🤗 Transformers](https://huggingface.co/docs/transformers) library. It works like a first-line support agent: it answers from the official documentation and cites its sources. When it isn't confident, it says so and offers to escalate the question to a human expert.

## Features

| Requirement (cahier des charges) | Implementation |
|---|---|
| Answer common technical questions about a product | Corpus: the official Transformers v4.46.3 English docs (143 pages, 1,351 chunks) |
| Multi-passage retrieval with re-ranking | Hybrid retrieval (dense **bge-small** in **FAISS** + **BM25**, merged with Reciprocal Rank Fusion), then **cross-encoder** re-ranking (`ms-marco-MiniLM-L-6-v2`) |
| Flag uncertain answers with a confidence score | Re-ranker probability + a grounding check of every answer sentence → high / medium / low badge; the LLM is told to abstain when the passages don't contain the answer |
| Suggest escalation to a human expert | Low confidence, abstention or an ungrounded answer → "Escalate" button that creates a support ticket (`logs/escalations.jsonl`) |
| Support-tool interface with conversation history | Streamlit chat with history, streamed answers, a sources panel, feedback buttons and a monitoring page |
| Cite sources | Post-hoc citation attribution: each sentence is linked to its most similar passage (cosine ≥ 0.62); sentences below the threshold are flagged as unsupported |
| Log queries to analyse performance | Every query is logged in SQLite (`logs/interactions.db`): confidence, sources, latency, feedback |
| LLM generates structured, beginner-friendly answers | Pluggable backends: local **Qwen2.5-1.5B-Instruct** (default, runs on a 6 GB GPU), **Claude** (API), **Ollama**, or extractive (no LLM) |
| Test questions with success/failure analysis and metrics | `eval/questions.jsonl` (47 questions: answerable, follow-up, ambiguous, out-of-scope) + `scripts/evaluate.py` |

## Architecture

```
                 ┌────────────── offline ──────────────┐
 Transformers    │ download_docs → ingest (clean MDX,  │   data/index/
 docs (GitHub) ──▶ split by headings, 260-word chunks) ├──▶ dense.faiss + bm25.pkl
                 │ → embed (bge-small) + BM25           │
                 └──────────────────────────────────────┘
                 ┌────────────── online ───────────────┐
 user question ──▶ contextualise follow-ups             │
                 │ → dense top-30 ∪ BM25 top-30 → RRF   │
                 │ → cross-encoder re-rank → top-4      │
                 │ → fuse with dense order → top-4      │
                 │ → confidence < 0.05 ? refuse+escalate│──▶ answer + [n] citations
                 │ → LLM (grounded prompt, must cite    │    + confidence badge
                 │   or say "I'm not sure")             │    + escalate button
                 │ → citation attribution + grounding   │
                 └──────────────┬───────────────────────┘
                                ▼
                   logs/interactions.db, logs/escalations.jsonl
```

Code layout:

```
src/supportbot/
  config.py      config.yaml loader
  ingest.py      cleaning + section-aware chunking
  index.py       FAISS + BM25 index building
  models.py      cached embedder / re-ranker
  retriever.py   dense, BM25, RRF fusion, cross-encoder re-ranking
  llm.py         prompts + backends (hf, anthropic, ollama, extractive), streaming
  attribution.py post-hoc citations and grounding check
  pipeline.py    prepare → generate/stream → finalize: confidence, escalation
  logger.py      SQLite query log, tickets, statistics
app.py           Streamlit chat interface
scripts/         download_docs.py, build_index.py, ask.py (CLI), evaluate.py
app_pages/       chat.py (support chat), stats.py (monitoring)
eval/            questions.jsonl, results/ (metrics, charts, per-question table)
report/          project report (HTML source + PDF)
```

## Prerequisites

- Python 3.10 to 3.12 (3.13+ isn't supported yet by some ML libraries)
- Git (to download the docs)
- Recommended: an NVIDIA GPU with ≥ 4 GB of memory for the local LLM. Without a GPU, use `--backend extractive`, Ollama or Claude.
- About 6 GB of disk space (PyTorch + models)

## Installation

```powershell
git clone https://github.com/ezerbenzarti/Support-Bot.git supportbot
cd supportbot
py -3.12 -m venv .venv
.venv\Scripts\activate
# GPU (CUDA 12.4) build of PyTorch; skip this line for CPU only
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

On Linux or macOS, use `python3.12 -m venv .venv` and `source .venv/bin/activate`.

## Usage

1. **Build the index.** This downloads the docs, chunks them and embeds them (about 1 minute on a GPU):
   ```powershell
   python scripts/build_index.py
   ```
2. **Chat in the browser:**
   ```powershell
   streamlit run app.py
   ```
3. **Or use the command line:**
   ```powershell
   python scripts/ask.py "How do I load a model in 4-bit?"
   python scripts/ask.py              # interactive mode
   ```
4. **Run the evaluation:**
   ```powershell
   python scripts/evaluate.py          # retrieval ablation + calibration
   python scripts/evaluate.py --llm    # + end-to-end answers
   ```
   Results go to `eval/results/`: `summary.md`, `results.json` and two charts.

### Choosing the LLM

Set `llm.backend` in `config.yaml`, or set the `SUPPORTBOT_BACKEND` environment variable:

| Backend | What you need |
|---|---|
| `hf` (default when nothing else is available) | Nothing: downloads `Qwen/Qwen2.5-1.5B-Instruct` (~3 GB) on first use |
| `anthropic` | `pip install anthropic` and an `ANTHROPIC_API_KEY` |
| `ollama` | A running [Ollama](https://ollama.com) with `ollama pull qwen2.5:3b` |
| `extractive` | Nothing: returns the best passage without generating text |

`auto` picks Claude if an API key is set, then Ollama if it's running, then the local model.

## Configuration

All parameters are in [`config.yaml`](config.yaml): chunk size and overlap, models, retrieval depths (`dense_k`, `bm25_k`, `candidates`, `final_k`), and the confidence thresholds. The thresholds were calibrated with `scripts/evaluate.py` (see the threshold sweep in `eval/results/summary.md`).

## Results

Evaluated on 47 questions (30 common, 2 follow-up, 5 ambiguous, 10 out-of-scope), local Qwen2.5-1.5B on an RTX 3050 laptop GPU.

| Retrieval | Hit@1 strict | Hit@1 judged | Hit@4 judged | MRR@10 judged | Latency |
|---|---|---|---|---|---|
| Dense (bge-small + FAISS) | 0.97 | 1.00 | 1.00 | 1.00 | 29 ms |
| BM25 | 0.69 | 0.72 | 0.97 | 0.83 | 8 ms |
| Hybrid (RRF) | 0.84 | 0.88 | 1.00 | 0.92 | 40 ms |
| Hybrid + re-rank | 0.78 | 0.91 | 1.00 | 0.95 | 169 ms |
| **Final** (re-rank fused with dense) | 0.88 | 0.94 | 1.00 | 0.96 | 167 ms |

- In-scope questions answered without escalation: **97%**; answers containing the expected technical element: **90%**; answers citing a relevant page: **100%**
- Out-of-scope questions refused: **90%**; ambiguous questions escalated: **80%**
- Median latency: retrieval 176 ms, generation 25.3 s. With streaming and models already loaded, the first text appears after 0.93 s (median of 12 questions, range 0.59 to 1.82 s, `scripts/measure_latency.py`)

Full tables: [`eval/results/summary.md`](eval/results/summary.md). Project report: [`report/rapport.pdf`](report/rapport.pdf) (French).

Tip: once the models are downloaded, set `HF_HUB_OFFLINE=1` to skip the Hugging Face Hub network checks at startup.

**How to read these numbers.** There is no held-out test set: the retrieval configuration, the confidence thresholds and the follow-up rule were chosen on these same 47 questions, so the scores are optimistic. *Strict* labels were written before any run. *Judged* labels add pages considered relevant afterwards, mostly from page ids and section titles, without a second annotator.

## Limitations

- The corpus is one documentation version (v4.46.3). Questions about newer features get "not sure".
- A 1.5B-parameter model sometimes paraphrases loosely. Retrieval does most of the work, and a stronger backend (Claude, or a bigger Ollama model) gives better answers.
- Confidence comes from the re-ranker score, which measures topical relevance. It's a good signal for out-of-scope questions but not a guarantee that an answer is correct.
