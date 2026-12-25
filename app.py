"""Streamlit entry point: the explainer first, the full lab second."""

import sys
from pathlib import Path

# Plotly looks pandas up without waiting for it to finish loading, which crashes when several
# visitors arrive at a freshly started app. Importing it here first makes them wait.
import pandas  # noqa: F401
import streamlit as st

# Source deployments (e.g. Streamlit Community Cloud) do not install the local package.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

st.set_page_config(page_title="Does wiring matter?", page_icon="◯", layout="wide")
st.markdown(
    """<style>
.block-container {max-width:1080px; padding-top:5rem;}
h1 {font-size:3.4rem !important; line-height:1.05 !important; letter-spacing:-.02em;}
h2 {font-size:2.3rem !important; margin-top:2.5rem;}
.kicker {color:#a03a6c; font-size:12px; letter-spacing:.14em; font-weight:700;}
.subtitle {font-size:18px; max-width:680px; margin-bottom:24px; line-height:1.6;}
.takeaway {background:#0b1424; color:#f6ede7; padding:28px 32px; margin:20px 0;
 font-size:18px; line-height:1.65;}
.takeaway b {color:#e9a7c4;}
@media(max-width:640px) {h1 {font-size:2.5rem !important;} .takeaway {padding:22px;}}
</style>""",
    unsafe_allow_html=True,
)
st.navigation(
    [
        st.Page("views/explainer.py", title="Does wiring matter?", default=True),
        st.Page("views/lab.py", title="Advanced lab", url_path="lab"),
    ],
    position="top",
).run()
