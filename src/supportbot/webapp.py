"""Streamlit helpers shared by the pages (cached resources, answer rendering)."""
from __future__ import annotations

import streamlit as st

from .logger import create_ticket, set_feedback
from .pipeline import Answer, SupportBot

LEVELS = {
    "high": ("High confidence", "green", ":material/verified:"),
    "medium": ("Medium confidence: check the sources", "orange", ":material/info:"),
    "low": ("Not confident", "red", ":material/help:"),
}


@st.cache_resource(show_spinner="Loading the search index and models...")
def load_bot() -> SupportBot:
    bot = SupportBot()
    bot.retriever.search("warm up", k=1)  # loads the embedder and re-ranker once
    return bot


def answer_to_message(ans: Answer, qid: str) -> dict:
    """Keep only what the UI needs, in plain types (session_state friendly)."""
    return {
        "role": "assistant", "content": ans.text, "qid": qid, "question": ans.question,
        "level": ans.level, "confidence": ans.confidence, "escalate": ans.escalate,
        "cited": ans.cited, "backend": ans.backend, "latency": ans.latency_ms,
        "support": {"sentences": ans.support.sentences, "unsupported": ans.support.unsupported},
        "sources": [{"title": h.chunk["title"], "section": h.chunk["section"], "url": h.chunk["url"],
                     "prob": h.rerank_prob or 0.0, "text": h.chunk["text"]} for h in ans.hits],
        "ticket": None,
    }


@st.dialog("Escalate to a human expert")
def escalate_dialog(msg: dict) -> None:
    st.write("A support engineer will review the question and the bot's answer.")
    st.text_area("Your question", msg["question"], disabled=True)
    with st.form("ticket", border=False):
        contact = st.text_input("Contact (optional)", placeholder="email or username")
        note = st.text_area("Anything to add? (optional)", placeholder="error message, versions, what you tried...")
        if st.form_submit_button("Create ticket", type="primary", icon=":material/send:"):
            msg["ticket"] = create_ticket(msg["qid"], msg["question"], msg["content"], contact, note)
            st.rerun()


def _save_feedback(qid: str, key: str) -> None:
    value = st.session_state.get(key)
    if value is not None:
        set_feedback(qid, int(value))


def render_answer(msg: dict, show_details: bool) -> None:
    st.markdown(msg["content"])
    label, color, icon = LEVELS[msg["level"]]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(f"{label} ({msg['confidence']:.2f})", color=color, icon=icon)
        st.feedback("thumbs", key=f"fb_{msg['qid']}", on_change=_save_feedback,
                    args=(msg["qid"], f"fb_{msg['qid']}"))

    sup = msg.get("support") or {}
    if sup.get("unsupported"):
        st.caption(f":material/warning: {sup['unsupported']} of {sup['sentences']} sentences could not be "
                   "matched to a source passage. Double-check them.")

    if msg["ticket"]:
        st.success(f"Ticket {msg['ticket']} created. A human expert will follow up.", icon=":material/task_alt:")
    elif msg["escalate"]:
        st.warning("I couldn't answer this reliably from the documentation.", title="Needs a human",
                   icon=":material/support_agent:")
        if st.button("Escalate to a human expert", key=f"esc_{msg['qid']}", type="primary",
                     icon=":material/person_raised_hand:"):
            escalate_dialog(msg)
    elif st.button("Still need help?", key=f"esc_{msg['qid']}", type="tertiary", icon=":material/person_raised_hand:"):
        escalate_dialog(msg)

    cited = [n for n in range(1, len(msg["sources"]) + 1) if n in msg["cited"]]
    used = cited or list(range(1, len(msg["sources"]) + 1))
    label = f"Sources ({len(cited)} cited)" if cited else f"Retrieved passages ({len(used)}, none cited)"
    with st.expander(label, icon=":material/menu_book:"):
        for n, s in enumerate(msg["sources"], 1):
            if n not in used and not show_details:
                continue
            where = f"{s['title']} › {s['section']}" if s["section"] else s["title"]
            st.markdown(f"**[{n}]** [{where}]({s['url']})  \n:gray[relevance {s['prob']:.2f}]")
            if show_details:
                st.caption(s["text"][:600] + ("…" if len(s["text"]) > 600 else ""))
    if show_details:
        lat = msg["latency"]
        st.caption(f"Backend: {msg['backend']} · retrieval {lat['retrieval']} ms · generation {lat['generation']} ms")
