"""SupportBot web interface: `streamlit run app.py`."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

st.set_page_config(page_title="SupportBot", page_icon=":material/support_agent:", layout="centered")

page = st.navigation(
    [
        st.Page("app_pages/chat.py", title="Support chat", icon=":material/support_agent:", default=True,
                help="Ask questions about the Hugging Face Transformers library. Answers cite the docs "
                     "and show a confidence level; uncertain cases can be escalated to a human."),
        st.Page("app_pages/stats.py", title="Monitoring", icon=":material/monitoring:",
                help="Usage statistics from the query log: volume, confidence levels, latency, "
                     "feedback and open escalation tickets."),
    ],
    position="top",
)
page.run()
