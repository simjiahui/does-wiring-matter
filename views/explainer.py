"""Public explainer. Every number shown comes from data/explainer.json."""

import json
from pathlib import Path

import numpy as np
import streamlit as st

from reservoir_topology_lab.explainer_plots import (
    error_figure,
    example_figure,
    memory_figure,
    pulse_figure,
)
from reservoir_topology_lab.fair import matched
from reservoir_topology_lab.topologies import Config, recurrent

NAMES = {"DL": "Line", "SC": "Ring", "CJ": "Ring with shortcuts", "Random": "Random"}
ABOUT = {
    "DL": "Each unit passes its signal to the next. At the end of the line, the signal is gone.",
    "SC": "A line with its ends joined. The signal keeps travelling round, fading as it goes.",
    "CJ": "A ring with extra two-way links that jump three units at a time.",
    "Random": "Each possible link exists with a 1 in 10 chance, with a random strength.",
}
CHART = {"displayModeBar": False}


@st.cache_data
def load():
    path = Path(__file__).resolve().parents[1] / "data" / "explainer.json"
    return json.loads(path.read_text(encoding="utf-8"))


results = load()
st.markdown('<div class="kicker">AN INTERACTIVE EXPLAINER</div>', unsafe_allow_html=True)
st.title("Does wiring matter?")
st.markdown(
    '<div class="subtitle">A reservoir computer learns from signals using a network that never '
    "changes. Only a simple readout at the end is trained. So if the network stays fixed, does it "
    "matter how it is connected? Pick a wiring and find out.</div>",
    unsafe_allow_html=True,
)

st.header("1. Pick a wiring")
chosen = (
    st.segmented_control(
        "Wiring", list(NAMES), default="SC", format_func=NAMES.get, label_visibility="collapsed"
    )
    or "SC"
)
name = NAMES[chosen]
st.write(ABOUT[chosen])
small = matched(Config(topology=chosen, n=24, density=0.1, seed=3), 0.95)
st.plotly_chart(
    pulse_figure(recurrent(small), line=chosen == "DL"),
    width="stretch", config=CHART, key=f"pulse_{chosen}",
)  # fmt: skip
st.caption(
    "Press “Send a pulse” to give one unit a single nudge. Darker means more active. "
    "This small network has 24 units; the experiments below use 60, all receiving the signal."
)

st.header("2. How long does it remember?")
st.write(
    "We feed in random numbers, then ask: from the network’s current state alone, how well can we "
    "recover the number from 10 steps ago? Or 30?"
)
feedback = st.select_slider(
    "Feedback strength: how strongly activity carries over to the next step",
    [0.5, 0.6, 0.7, 0.8, 0.9],
    value=0.9,
)
curves = {k: v[str(feedback)] for k, v in results["memory"].items()}
st.plotly_chart(memory_figure(curves, NAMES, chosen), width="stretch", config=CHART, key="memory")
totals = {k: float(np.sum(v, axis=1).mean()) for k, v in curves.items()}
for column, kind in zip(st.columns(4), NAMES):
    column.metric(NAMES[kind], f"{totals[kind]:.0f} steps")
st.caption(
    "Memory score: recovery added up over the last 40 steps, averaged over 20 repeats. "
    f"The shaded band shows the range for the {name.lower()} network."
)

st.header("3. Can it predict what comes next?")
st.write(
    "Now a harder signal: the Mackey–Glass equation, which looks almost regular but is chaotic. "
    "How far ahead should the network predict?"
)
horizon = (
    st.segmented_control(
        "Steps ahead",
        [1, 5, 10, 20],
        default=20,
        format_func=lambda h: "1 step" if h == 1 else f"{h} steps",
        label_visibility="collapsed",
    )
    or 20
)
study = results["prediction"][str(horizon)]
labels = {**NAMES, "Linear": "Linear method"}
errors = {k: study["errors"][k] for k in labels}
st.plotly_chart(error_figure(errors, labels, chosen), width="stretch", config=CHART, key="errors")
st.caption(
    "Bars show the median over 20 separate stretches of signal; thin lines show the full range. "
    "Error is relative to how much the signal naturally varies: always guessing its average "
    "would score about 100%. "
    "The linear method uses only a weighted sum of up to 60 past values, with no network at all."
)
if horizon == 1:
    st.write(
        "**One step ahead, you don’t need a network.** The linear method does at least as well as "
        "all four. An impressive-looking one-step score says very little."
    )
else:
    ratio = np.median(errors["Linear"]) / np.median(errors[chosen])
    st.write(
        f"**{horizon} steps ahead, the network earns its place.** The linear method’s error is "
        f"{ratio:.1f} times that of the {name.lower()} network."
    )
example = study["example"]
st.plotly_chart(
    example_figure(
        example["truth"], example["predictions"][chosen], example["predictions"]["Linear"], name
    ),
    width="stretch", config=CHART, key="example",
)  # fmt: skip

st.header("So, does it matter?")
top = {k: float(np.sum(v["0.9"], axis=1).mean()) for k, v in results["memory"].items()}
far = {k: float(np.median(v)) for k, v in results["prediction"]["20"]["errors"].items()}
st.markdown(
    f"""<div class="takeaway"><b>Yes, but there is no single best wiring.</b> At the strongest
feedback here, the simple ring remembers about {top["SC"]:.0f} steps, against {top["Random"]:.0f}
for the random network. Yet the random network predicts this chaotic signal better: its error 20
steps ahead is {far["Random"]:.1%}, against {far["SC"]:.1%} for the ring. Remembering the past and
predicting the future are different jobs.</div>""",
    unsafe_allow_html=True,
)
with st.expander("How the comparison was kept fair"):
    st.markdown(
        """
- **Matched feedback.** Giving every wiring the same link strength is unfair, because more links
  mean more feedback. Here the overall feedback (the spectral radius) is matched instead. A line
  has no loop to match, so its links are as strong as the ring’s.
- **Equal tuning.** For prediction, each wiring chooses among the same settings, using separate
  validation data. The results shown are on data never used for fitting or choosing.
- **Repeats.** Every experiment runs 20 times, with new data and a new random network each time.
- **A wider check.** The ring remembered more than the random network in all 36 combinations of
  network size, feedback and input strength I tried, though at some settings only slightly.
"""
    )
with st.expander("What this doesn’t show"):
    st.markdown(
        """
- This is a teaching demo, not a benchmark. The prediction test uses one signal and one network
  size, and other signals may favour other wirings.
- “Memory” here means recovering past inputs with a linear readout. It isn’t the only kind.
- The random network differs from the ring in its link strengths as well as its wiring.
- The networks predict directly 1 to 20 steps ahead. They don’t run freely on their own output,
  which is a much harder test. You can try that in the Advanced lab.
"""
    )
with st.expander("See the numbers"):
    st.dataframe(
        [
            {
                "Wiring": labels[k],
                "Memory score": round(totals[k], 1) if k in totals else None,
                **{
                    f"Error, {h} ahead": f"{np.median(r['errors'][k]):.2%}"
                    for h, r in results["prediction"].items()
                },
            }
            for k in labels
        ],
        hide_index=True,
        width="stretch",
    )
st.divider()
st.markdown(
    "Made by [Jia Hui Sim](https://simjiahui.github.io/), as a companion to "
    "[my work on simple cycle reservoirs](https://simjiahui.github.io/publications/). "
    "The wirings follow [Martinuzzi (2025)](https://arxiv.org/abs/2507.06050), who compares ten "
    "of them; try them all in the Advanced lab, in the menu at the top."
)
