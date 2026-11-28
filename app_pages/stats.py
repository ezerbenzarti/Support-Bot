import json
import sqlite3

import pandas as pd
import streamlit as st

from supportbot.config import path
from supportbot.logger import stats

st.title("Monitoring", anchor=False)
st.caption("Computed from the query log (logs/interactions.db) and the escalation tickets.")


@st.cache_data(ttl=10)
def load_queries() -> pd.DataFrame:
    if not path("log_db").exists():
        return pd.DataFrame()
    with sqlite3.connect(path("log_db")) as con:
        return pd.read_sql("SELECT ts, question, level, confidence, escalated, feedback, backend, "
                           "retrieval_ms, generation_ms FROM queries ORDER BY ts DESC", con)


@st.cache_data(ttl=10)
def load_tickets() -> pd.DataFrame:
    p = path("escalations")
    if not p.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line])


df = load_queries()
if df.empty:
    st.info("No queries logged yet. Ask something in the support chat first.", icon=":material/info:")
    st.stop()

s = stats()
with st.container(horizontal=True):
    st.metric("Queries", s["queries"], border=True)
    st.metric("Uncertain answers", f"{(s['uncertain_rate'] or 0):.0%}", border=True)
    st.metric("Escalated", f"{(s['escalation_rate'] or 0):.0%}", border=True)
    st.metric("Median latency", f"{(df['retrieval_ms'] + df['generation_ms']).median() / 1000:.1f} s", border=True)

st.subheader("Answers by confidence level", anchor=False)
levels = df["level"].value_counts().reindex(["high", "medium", "low"], fill_value=0)
st.bar_chart(levels, x_label="Confidence level", y_label="Answers", horizontal=True, sort=False,
             alt="Bar chart of answer counts per confidence level")

st.subheader("Recent queries", anchor=False)
st.dataframe(
    df, hide_index=True, alt="Table of recent queries with confidence and latency",
    column_config={
        "ts": st.column_config.DatetimeColumn("Time", format="YYYY-MM-DD HH:mm"),
        "question": st.column_config.TextColumn("Question", width="large"),
        "level": "Level",
        "confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.2f"),
        "escalated": st.column_config.CheckboxColumn("Escalated"),
        "feedback": st.column_config.NumberColumn("Feedback (1 = 👍)"),
        "backend": "Backend",
        "retrieval_ms": st.column_config.NumberColumn("Retrieval (ms)"),
        "generation_ms": st.column_config.NumberColumn("Generation (ms)"),
    },
)

st.subheader("Escalation tickets", anchor=False)
tickets = load_tickets()
if tickets.empty:
    st.caption("No tickets yet.")
else:
    st.dataframe(tickets[["ticket", "ts", "question", "contact", "note", "status"]], hide_index=True,
                 alt="Table of escalation tickets")
