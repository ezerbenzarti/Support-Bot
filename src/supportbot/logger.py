"""Query logging (SQLite) and human-escalation tickets (JSONL)."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone

from .config import path

SCHEMA = """CREATE TABLE IF NOT EXISTS queries (
    id TEXT PRIMARY KEY, ts TEXT, session TEXT, question TEXT, retrieval_query TEXT,
    answer TEXT, level TEXT, confidence REAL, escalated INTEGER, sources TEXT,
    backend TEXT, retrieval_ms INTEGER, generation_ms INTEGER, feedback INTEGER)"""


def _db() -> sqlite3.Connection:
    p = path("log_db")
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p)
    con.execute(SCHEMA)
    return con


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_answer(ans, session: str) -> str:
    qid = uuid.uuid4().hex[:12]
    sources = [{"id": h.chunk["id"], "prob": round(h.rerank_prob or 0, 4)} for h in ans.hits]
    with _db() as con:
        con.execute("INSERT INTO queries VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            qid, now(), session, ans.question, ans.retrieval_query, ans.text, ans.level,
            round(ans.confidence, 4), int(ans.escalate), json.dumps(sources), ans.backend,
            ans.latency_ms.get("retrieval", 0), ans.latency_ms.get("generation", 0), None))
    return qid


def set_feedback(qid: str, value: int) -> None:
    with _db() as con:
        con.execute("UPDATE queries SET feedback=? WHERE id=?", (value, qid))


def create_ticket(qid: str, question: str, answer: str, contact: str, note: str) -> str:
    ticket = {"ticket": "T-" + uuid.uuid4().hex[:6].upper(), "ts": now(), "query_id": qid,
              "question": question, "bot_answer": answer, "contact": contact, "note": note,
              "status": "open"}
    p = path("escalations")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(ticket, ensure_ascii=False) + "\n")
    with _db() as con:
        con.execute("UPDATE queries SET escalated=1 WHERE id=?", (qid,))
    return ticket["ticket"]


def stats() -> dict:
    with _db() as con:
        row = con.execute("""SELECT COUNT(*), AVG(level='low'), AVG(escalated), AVG(retrieval_ms),
                             AVG(generation_ms), AVG(feedback=1) FROM queries""").fetchone()
        levels = dict(con.execute("SELECT level, COUNT(*) FROM queries GROUP BY level").fetchall())
    keys = ["queries", "uncertain_rate", "escalation_rate", "avg_retrieval_ms", "avg_generation_ms", "thumbs_up_rate"]
    return {**dict(zip(keys, row)), "levels": levels}
