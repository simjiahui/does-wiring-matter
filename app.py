"""Streamlit entry point: the explainer first, the full lab second."""

import importlib
import sys
import threading
from pathlib import Path

# Plotly looks pandas up without waiting for it to finish loading, which crashes when several
# visitors arrive at a freshly started app. Importing it here first makes them wait.
import pandas  # noqa: F401
import streamlit as st

# Source deployments (e.g. Streamlit Community Cloud) do not install the local package.
SOURCE = Path(__file__).resolve().parent / "src"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

# After an update, a running server can pair new pages with old modules still in memory.
# When the source files change, forget the old modules and import them all afresh. The lock
# lives on `sys` because this script reruns for every visitor; it makes simultaneous
# visitors wait, so that nobody clears a module that someone else is still importing.
lock = sys.__dict__.setdefault("_reservoir_import_lock", threading.RLock())
with lock:
    files = sorted((SOURCE / "reservoir_topology_lab").glob("*.py"))
    version = max(path.stat().st_mtime_ns for path in files)
    if getattr(sys, "_reservoir_source_version", None) != version:
        for name in [n for n in sys.modules if n.split(".")[0] == "reservoir_topology_lab"]:
            sys.modules.pop(name, None)
        for path in files:
            if path.stem != "__init__":
                importlib.import_module(f"reservoir_topology_lab.{path.stem}")
        sys._reservoir_source_version = version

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
h3 {font-size:1.6rem !important;}
.flow {display:flex; align-items:stretch; gap:14px; margin:8px 0;}
.stage {flex:1; border:1px solid #d8cbc4; padding:20px; display:flex; flex-direction:column;
 gap:8px; line-height:1.5;}
.stage img {height:64px; width:128px;}
.stage span {font-size:15px; color:#4b5561;}
.arrow {align-self:center; font-size:24px; color:#a03a6c;}
.caps {font-size:14px; color:#4b5561; margin-bottom:8px;}
.scores {display:grid; grid-template-columns:repeat(4,1fr); gap:10px;}
.score {border:1px solid #d8cbc4; padding:12px 16px; display:flex; flex-direction:column;}
.score span {font-size:14px;} .score b {font-size:30px; font-weight:400; line-height:1.3;}
.score.on {border:2px solid #a03a6c; padding:11px 15px;}
/* Previews are not buttons, so they should not look like them. */
.signals {grid-template-columns:repeat(5,1fr);}
.signals .score, .signals .score.on {border:0; padding:4px 6px;}
.signals .on span {font-weight:700;}
.signals img {width:100%; height:50px;}
@media(max-width:640px) {.scores {grid-template-columns:1fr 1fr;}
 .signals {grid-template-columns:repeat(3,1fr);} .flow {flex-direction:column;}
 .arrow {transform:rotate(90deg);}}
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
