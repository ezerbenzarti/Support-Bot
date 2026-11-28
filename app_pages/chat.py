import time
import uuid

import streamlit as st

from supportbot.logger import log_answer
from supportbot.pipeline import Answer
from supportbot.webapp import answer_to_message, load_bot, render_answer

SUGGESTIONS = {
    ":material/download: Install Transformers": "How do I install Transformers with pip?",
    ":material/memory: Load a model in 4-bit": "How can I load a model in 4-bit or 8-bit to save memory?",
    ":material/model_training: Fine-tune with Trainer": "How do I fine-tune a pretrained model with the Trainer class?",
    ":material/error: CUDA out of memory": "I get a CUDA out of memory error during training. What can I do?",
}

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.session_id = uuid.uuid4().hex[:8]

with st.sidebar:
    st.header("SupportBot")
    st.caption("Answers come from the Hugging Face Transformers v4.46.3 documentation.")
    show_details = st.toggle("Show retrieval details", value=False)
    if st.button("New conversation", icon=":material/add_comment:", width="stretch"):
        st.session_state.messages = []
        st.rerun()

st.title("Transformers support", anchor=False)

bot = load_bot()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_answer(msg, show_details)

prompt = st.chat_input("Ask a question about Transformers", submit_mode="disable", key="chat")

if not st.session_state.messages:
    suggestions = st.empty()
    selected = suggestions.pills("Try asking:", list(SUGGESTIONS), label_visibility="collapsed")
    if selected:
        prompt = SUGGESTIONS[selected]
    if prompt:
        suggestions.empty()

if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        t0 = time.perf_counter()
        with st.status(":shimmer[Searching the documentation]", type="compact") as status:
            prep = bot.prepare(prompt, history)
            hits = prep.hits if isinstance(prep, Answer) else prep["hits"]
            for n, h in enumerate(hits, 1):
                st.write(f"[{n}] {h.chunk['title']} › {h.chunk['section'] or '-'} (relevance {h.rerank_prob:.2f})")
            status.update(label=f"Searched the documentation in {time.perf_counter() - t0:.1f} s", state="complete")
        if isinstance(prep, Answer):  # refused before generation
            ans = prep
        else:
            draft = st.empty()  # the streamed draft is replaced by the final, cited answer
            t1 = time.perf_counter()
            with draft.container():
                text = st.write_stream(bot.backend.stream(bot.messages(prep, history)))
            draft.empty()
            ans = bot.finalize(prep, text if isinstance(text, str) else "".join(map(str, text)),
                               round((time.perf_counter() - t1) * 1000))
        qid = log_answer(ans, st.session_state.session_id)
        msg = answer_to_message(ans, qid)
        st.session_state.messages.append(msg)
        render_answer(msg, show_details)
