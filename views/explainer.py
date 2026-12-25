"""Public explainer. Every number shown comes from data/explainer.json."""

import base64
import json
import re
from pathlib import Path

import numpy as np
import streamlit as st

from reservoir_topology_lab.explainer_plots import (
    error_figure,
    example_figure,
    memory_figure,
    pulse_figure,
    recall_figure,
    sparkline,
)
from reservoir_topology_lab.explainer_text import (
    NAMES,
    SIGNALS,
    THE,
    memory_sentence,
    memory_totals,
    percent,
    prediction_sentence,
    recall_sentence,
)
from reservoir_topology_lab.fair import matched
from reservoir_topology_lab.topologies import Config, recurrent

ABOUT = {
    "DL": "Each unit passes its signal to the next. At the end of the line, the signal is gone.",
    "SC": "A line with its ends joined. The signal keeps travelling round, fading as it goes.",
    "CJ": "A ring with extra two-way links that jump three units at a time. The signal splits up.",
    "Random": "Units are linked by chance, with random strengths. The signal scatters.",
}
CHART = {"displayModeBar": False}
STEPS = """
<div class="flow">
  <div class="stage"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 60">
    <path d="M6 32 C16 4 26 4 36 32 S56 60 66 32 S86 6 94 30 S108 44 114 26" fill="none"
      stroke="#182b41" stroke-width="2.5"/></svg>
    <b>1. A signal goes in</b><span>Something that changes over time, one number at a time.</span>
  </div>
  <div class="arrow" aria-hidden="true">→</div>
  <div class="stage"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 60">
    <g stroke="#7b8794" stroke-width="1.6" fill="none"><path d="M60 8 L84 20 L84 42 L60 54 L36 42
      L36 20 Z"/></g><g fill="#fffaf7" stroke="#182b41" stroke-width="1.8">
    <circle cx="60" cy="8" r="6"/><circle cx="84" cy="42" r="6"/><circle cx="60" cy="54" r="6"/>
    <circle cx="36" cy="42" r="6"/><circle cx="36" cy="20" r="6"/>
    <circle cx="84" cy="20" r="6" fill="#a03a6c"/></g></svg>
    <b>2. A fixed network reacts</b><span>Its links never change. Each new number stirs it up,
    on top of what is left from before.</span>
  </div>
  <div class="arrow" aria-hidden="true">→</div>
  <div class="stage"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 60">
    <g stroke="#7b8794" stroke-width="1.6"><path d="M22 12 L78 30 M22 30 L78 30 M22 48 L78 30"/></g>
    <g fill="#fffaf7" stroke="#182b41" stroke-width="1.8"><circle cx="22" cy="12" r="6"/>
    <circle cx="22" cy="30" r="6"/><circle cx="22" cy="48" r="6"/></g>
    <rect x="76" y="20" width="22" height="20" fill="#a03a6c"/></svg>
    <b>3. A readout learns</b><span>It watches the network and learns to give an answer. This is the
    only part that is trained.</span>
  </div>
</div>
"""


def as_image(match):
    """Streamlit strips inline SVG from HTML, but allows it as an image source."""
    source = base64.b64encode(match[0].encode()).decode()
    return f'<img alt="" src="data:image/svg+xml;base64,{source}">'


DATA = Path(__file__).resolve().parents[1] / "data" / "explainer.json"


@st.cache_data(max_entries=1)
def load(version):
    """`version` is the file's modification time, so an updated file is read again."""
    return json.loads(DATA.read_text(encoding="utf-8"))


def choice(label, options, default, names=str):
    """A segmented control that cannot be left empty."""
    picked = st.segmented_control(label, options, default=default, format_func=names)
    return default if picked is None else picked


results = load(DATA.stat().st_mtime_ns)
st.markdown('<div class="kicker">AN INTERACTIVE EXPLAINER</div>', unsafe_allow_html=True)
st.title("Does wiring matter?")
st.markdown(
    '<div class="subtitle">Some computers learn from signals using a network that never changes. '
    "So does it matter how that network is connected? Pick a wiring and find out.</div>",
    unsafe_allow_html=True,
)

st.header("First, what is a reservoir computer?")
st.write(
    "Drop a stone in a pond and ripples spread out. Look closely at the ripples, and you can work "
    "out what fell in, and roughly when. A **reservoir computer** uses the same idea: a signal "
    "makes ripples in a network, and we learn to read them."
)
st.html(re.sub(r"<svg.*?</svg>", as_image, STEPS, flags=re.S))

st.header("1. Pick a wiring")
chosen = choice("Four ways to connect the same units", list(NAMES), "SC", NAMES.get)
st.write(ABOUT[chosen])
small = matched(Config(topology=chosen, n=24, density=0.1, seed=3), 0.95)
st.plotly_chart(
    pulse_figure(recurrent(small), line=chosen == "DL"),
    width="stretch", config=CHART, key=f"pulse_{chosen}",
)  # fmt: skip
st.caption(
    "Press “Send a pulse” to nudge one unit and watch the ripple. Darker means more active. "
    "This is a small network of 24 units; the results below use 60."
)

st.header("2. How long does it remember?")
st.write(
    "We feed the network one random number after another. Later, we look only at the network and "
    "try to work out what an earlier number was."
)
after = choice(
    "How long after each number arrived?",
    [1, 5, 15, 30],
    15,
    lambda k: "1 step" if k == 1 else f"{k} steps",
)
feedback = st.select_slider(
    "Feedback strength: how much of each ripple carries over to the next step",
    [0.5, 0.6, 0.7, 0.8, 0.9],
    value=0.9,
)
curves = {k: v[str(feedback)] for k, v in results["memory"].items()}
recall = results["recall"][chosen][str(feedback)]
st.plotly_chart(
    recall_figure(recall["inputs"], recall["recalled"][str(after)], THE[chosen][4:]),
    width="stretch", config=CHART, key="recall",
)  # fmt: skip
share = float(np.mean(curves[chosen], axis=0)[after - 1])
st.write(recall_sentence(chosen, after, share))

st.subheader("All four, side by side")
st.plotly_chart(memory_figure(curves, NAMES, chosen), width="stretch", config=CHART, key="memory")
totals = memory_totals(curves)
st.write(memory_sentence(chosen, totals))
cards = "".join(
    f'<div class="score{" on" if k == chosen else ""}"><span>{NAMES[k]}</span>'
    f"<b>{totals[k]:.0f}</b></div>"
    for k in NAMES
)
st.html(f'<div class="caps">Memory score, out of 40</div><div class="scores">{cards}</div>')
with st.expander("Why does this happen?"):
    st.markdown(
        """
- **Line and ring:** each number moves along one unit per step, like people in a queue. Numbers
  that arrived at different times sit in different places, so they stay easy to tell apart. In the
  ring, a number that has gone all the way round meets newer ones, but by then it has faded.
- **Ring with shortcuts:** a number can reach the same unit by several routes, at different times.
  Old and new numbers land on top of each other, and become hard to separate.
- **Random:** the same mixing happens, with no pattern to it. That is also why its results vary
  more from one random network to the next.
"""
    )
with st.expander("How we measured this"):
    st.markdown(
        """
- The memory score adds up how much can be recovered (from 0 to 100%) for each of the last 40
  steps. “Recovered” means the squared correlation between the real and recalled numbers.
- Scores and curves are averages over 20 repeats. The shaded band shows the full range for the
  wiring you picked. The columns and dots show part of one repeat.
- The numbers used for scoring were never used for training.
"""
    )

st.header("3. Can it predict what comes next?")
st.write(
    "Now the network has to look forward. Try different signals: some suit a network, and some "
    "don’t. For comparison, we also try a **simple formula** that adds up past values, with no "
    "network at all."
)
signal = choice("Pick a signal", list(SIGNALS), "Mackey–Glass", lambda k: SIGNALS[k][0])
previews = "".join(
    f'<div class="score{" on" if k == signal else ""}">'
    + as_image([sparkline(results["prediction"][k]["1"]["example"]["truth"], k == signal)])
    + f"<span>{SIGNALS[k][0]}</span></div>"
    for k in SIGNALS
)
st.html(f'<div class="scores signals">{previews}</div>')
st.write(SIGNALS[signal][1])
horizon = choice(
    "How far ahead?", [1, 5, 10, 20], 20, lambda h: "1 step" if h == 1 else f"{h} steps"
)
study = results["prediction"][signal][str(horizon)]
labels = {**NAMES, "Linear": "Simple formula"}
errors = {k: study["errors"][k] for k in labels}
example = study["example"]
st.plotly_chart(
    example_figure(
        example["truth"],
        example["predictions"][chosen],
        example["predictions"]["Linear"],
        NAMES[chosen],
    ),
    width="stretch", config=CHART, key="example",
)  # fmt: skip
st.write(prediction_sentence(chosen, horizon, errors))
st.plotly_chart(error_figure(errors, labels, chosen), width="stretch", config=CHART, key="errors")
with st.expander("Why does this happen?"):
    st.markdown(f"**Network or simple formula?** {SIGNALS[signal][2]}")
    if signal in ("Mackey–Glass", "Lorenz", "Rössler"):
        st.markdown(
            """
**Which wiring?** On all three chaotic signals, the random network or the ring with shortcuts does
best from 5 steps ahead. This is **a likely explanation, not something we tested here:** both of
them mix the past in many ways, which may give the readout more to work with. The same mixing that
blurs their memory could be what helps them predict.
"""
        )
    if signal == "Mackey–Glass":
        st.markdown(
            "One thing we did rule out, for this signal: the random network also receives its "
            "input in a random way. When both networks received it in the same way, the random "
            "one still predicted better than the ring."
        )
with st.expander("How we measured this"):
    st.markdown(
        """
- Bars show the median over 20 separate stretches of signal. Thin lines show the full range.
- Error is relative to how much the signal naturally varies. Always guessing its average would
  score about 100%.
- The simple formula is a weighted sum of up to 60 past values (linear regression).
- We name a winner only if it beats the runner-up in at least 15 of the 20 repeats.
- The butterfly and spiral signals really have three parts. The networks see only the first.
- “Steps” are not the same length in every signal, so compare methods within a signal, not
  errors between signals.
"""
    )

st.header("So, does it matter?")
top = memory_totals({k: v["0.9"] for k, v in results["memory"].items()})
st.markdown(
    f"""<div class="takeaway"><b>Yes, but the best wiring depends on the job and the signal.</b>
For remembering, the simple ring does best: it scores {top["SC"]:.0f} out of 40, against
{top["Random"]:.0f} for the random network. For predicting chaotic signals 5 or more steps
ahead, the random network or the ring with shortcuts does best. For a noisy rhythm, a simple
formula beats them all. And when a signal is mostly chance, no wiring can save you.</div>""",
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
  network size, feedback and input strength we tried, though at some settings only slightly.
"""
    )
with st.expander("What this doesn’t show"):
    st.markdown(
        """
- This is a teaching demo, not a benchmark. The prediction test uses five signals made from
  equations and one network size. Real-world data may behave differently.
- “Memory” here means recovering past inputs with a simple readout. It isn’t the only kind.
- The random network differs from the ring in its link strengths as well as its wiring.
- The networks predict directly 1 to 20 steps ahead. They don’t run freely on their own output,
  which is a much harder test. You can try that in the Advanced lab.
"""
    )
with st.expander("See the numbers"):
    st.caption(f"Prediction errors are for the signal “{SIGNALS[signal][0]}”.")
    st.dataframe(
        [
            {
                "Wiring": labels[k],
                "Memory score": round(totals[k], 1) if k in totals else None,
                **{
                    f"Error, {h} ahead": percent(np.median(r["errors"][k]))
                    for h, r in results["prediction"][signal].items()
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
    "[our work on simple cycle reservoirs](https://simjiahui.github.io/publications/). "
    "The wirings follow [Martinuzzi (2025)](https://arxiv.org/abs/2507.06050), who compares ten "
    "of them; try them all in the Advanced lab, in the menu at the top. "
    "The code is on [GitHub](https://github.com/simjiahui/does-wiring-matter)."
)
