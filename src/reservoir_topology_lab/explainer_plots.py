"""Figures for the explainer. One accent for the chosen wiring; everything else recedes."""

import numpy as np
import plotly.graph_objects as go

from .explainer_text import percent
from .topologies import graph

INK, MUTED, ACCENT, QUIET, GRID = "#182b41", "#58616c", "#a03a6c", "#a8a4a4", "#e2d6cf"
SURFACE = "#f6ede7"


def base(fig, height):
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color=MUTED, size=13),
        margin=dict(l=10, r=10, t=20, b=10),
        hoverlabel=dict(bgcolor=INK, font_color=SURFACE),
        showlegend=False,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def pulse_states(w, steps):
    """Activity after one unit receives a single input of 1 and the input then stops."""
    states = np.zeros((steps + 1, len(w)))
    states[0, 0] = 1.0
    for t in range(steps):
        states[t + 1] = np.tanh(w @ states[t])
    return states


def pulse_figure(w, steps=40, line=False):
    n = len(w)
    states = np.abs(pulse_states(w, steps))
    if line:
        # Snake across rows so a long line stays readable on a phone.
        width = 6
        pos = {
            i: (i % width if (i // width) % 2 == 0 else width - 1 - i % width, -(i // width))
            for i in range(n)
        }
    else:
        # Start at the top and run clockwise.
        angle = np.pi / 2 - 2 * np.pi * np.arange(n) / n
        pos = {i: (np.cos(angle[i]), np.sin(angle[i])) for i in range(n)}
    fig = go.Figure()
    for source, target in graph(w).edges():
        if source == target:
            continue
        a, b = np.array(pos[source]), np.array(pos[target])
        fig.add_annotation(
            x=b[0], y=b[1], ax=a[0], ay=a[1],
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.2,
            arrowcolor="#9aa3ad", standoff=11, startstandoff=11, text="",
        )  # fmt: skip

    def nodes(t):
        return go.Scatter(
            x=[pos[i][0] for i in range(n)],
            y=[pos[i][1] for i in range(n)],
            mode="markers",
            marker=dict(
                size=19,
                color=states[t].tolist(),  # animation frames do not decode NumPy arrays
                colorscale=[[0, "#fffaf7"], [0.35, "#e9a7c4"], [1, "#8c2559"]],
                cmin=0,
                cmax=0.8,
                line=dict(color=INK, width=1.2),
            ),
            text=[f"Unit {i + 1}: activity {states[t, i]:.2f}" for i in range(n)],
            hoverinfo="text",
        )

    fig.add_trace(nodes(0))
    fig.frames = [go.Frame(data=[nodes(t)], name=str(t)) for t in range(steps + 1)]
    frame = dict(duration=160, redraw=False)
    fig = base(fig, 510)
    fig.update_layout(
        margin=dict(l=10, r=10, t=10, b=135),
        updatemenus=[
            dict(
                type="buttons", direction="left", x=0, y=-0.01, xanchor="left", yanchor="top",
                showactive=False, bgcolor=SURFACE, bordercolor=INK, font=dict(color=INK),
                buttons=[
                    dict(
                        label="▶ Send a pulse",
                        method="animate",
                        args=[
                            [str(t) for t in range(steps + 1)],
                            dict(frame=frame, transition=dict(duration=0), mode="immediate"),
                        ],
                    )
                ],
            )
        ],
        sliders=[
            dict(
                x=0, len=1, y=-0.12, yanchor="top", pad=dict(t=0), tickcolor="rgba(0,0,0,0)",
                currentvalue=dict(prefix="Step ", font=dict(color=INK)), ticklen=0,
                activebgcolor=ACCENT, bgcolor=GRID,
                font=dict(color="rgba(0,0,0,0)"),
                steps=[
                    dict(
                        label=str(t),
                        method="animate",
                        args=[[str(t)], dict(frame=frame, mode="immediate")],
                    )
                    for t in range(steps + 1)
                ],
            )
        ],
    )  # fmt: skip
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x")
    return fig


def memory_figure(curves, names, chosen):
    """curves[kind] is repeats x delays."""
    fig = go.Figure()
    order = [k for k in curves if k != chosen] + [chosen]
    for kind in order:
        values = np.asarray(curves[kind])
        delays, mean = np.arange(1, values.shape[1] + 1), values.mean(0)
        on = kind == chosen
        if on:
            fig.add_trace(
                go.Scatter(
                    x=np.r_[delays, delays[::-1]],
                    y=np.r_[values.max(0), values.min(0)[::-1]],
                    fill="toself",
                    fillcolor="rgba(160,58,108,.16)",
                    line=dict(width=0),
                    hoverinfo="skip",
                )
            )
        fig.add_trace(
            go.Scatter(
                x=delays,
                y=mean,
                mode="lines",
                name=names[kind],
                line=dict(color=ACCENT if on else QUIET, width=3 if on else 2),
                hovertemplate="%{y:.0%}<extra>" + names[kind] + "</extra>",
            )
        )
    fig = base(fig, 380)
    fig.update_layout(hovermode="x unified", margin=dict(l=10, r=10, t=20, b=10))
    fig.update_xaxes(title="How many steps ago the signal arrived", range=[0.5, 40.5])
    fig.update_yaxes(title="How much can be recovered", tickformat=".0%", range=[0, 1.03])
    # Label each curve where it crosses 50%, staggered so close curves stay readable.
    short = {"CJ": "Shortcuts"}
    heights = {"DL": 0.34, "SC": 0.62, "CJ": 0.5, "Random": 0.5}
    for kind in order:
        mean = np.asarray(curves[kind]).mean(0)
        below = np.flatnonzero(mean < heights[kind])
        x = below[0] + 1 if len(below) else len(mean)
        fig.add_annotation(
            x=x, y=mean[x - 1], text=short.get(kind, names[kind]), showarrow=False,
            xanchor="right" if kind == "DL" else "left", xshift=-8 if kind == "DL" else 8,
            font=dict(color=INK if kind == chosen else MUTED, size=13), bgcolor=SURFACE,
        )  # fmt: skip
    return fig


def error_figure(errors, names, chosen):
    order = sorted(errors, key=lambda k: -np.median(errors[k]))
    medians = [float(np.median(errors[k])) for k in order]
    fig = go.Figure(
        go.Bar(
            x=medians,
            y=[names[k] for k in order],
            orientation="h",
            marker=dict(color=[ACCENT if k == chosen else QUIET for k in order], cornerradius=4),
            width=0.55,
            error_x=dict(
                type="data",
                array=[max(errors[k]) - m for k, m in zip(order, medians)],
                arrayminus=[m - min(errors[k]) for k, m in zip(order, medians)],
                color=INK,
                thickness=1.2,
                width=4,
            ),
            customdata=[[min(errors[k]), max(errors[k])] for k in order],
            hovertemplate="median %{x:.3%}<br>range %{customdata[0]:.3%}–%{customdata[1]:.3%}"
            "<extra>%{y}</extra>",
        )
    )
    for kind, median in zip(order, medians):
        fig.add_annotation(
            x=max(errors[kind]), y=names[kind], text=percent(median),
            showarrow=False, xanchor="left", xshift=9, font=dict(color=INK),
        )  # fmt: skip
    fig = base(fig, 290)
    fig.update_xaxes(
        title="Typical error (shorter is better)",
        tickformat=".3%" if max(medians) < 0.001 else ".2%" if max(medians) < 0.01 else ".0%",
        nticks=6,
        range=[0, 1.18 * max(max(errors[k]) for k in order)],
    )
    fig.update_yaxes(showgrid=False, tickfont=dict(color=INK))
    return fig


def example_figure(truth, chosen, linear, name):
    fig = go.Figure()
    for values, label, line in [
        (linear, "Simple formula", dict(color="#4f7fa0", width=1.8, dash="dot")),
        (truth, "What really happened", dict(color=INK, width=2)),
        (chosen, name, dict(color=ACCENT, width=2, dash="dash")),
    ]:
        fig.add_trace(
            go.Scatter(y=values, name=label, line=line, hovertemplate="%{y:.2f}")
        )  # fmt: skip
    fig = base(fig, 300)
    fig.update_layout(
        hovermode="x unified",
        showlegend=True,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=INK)),
    )
    fig.update_xaxes(title="Time step in unseen data")
    fig.update_yaxes(title="Signal")
    return fig


def recall_figure(inputs, recalled, name):
    """Grey columns are the real inputs; dots are what the readout recovers."""
    step = np.arange(1, len(inputs) + 1)
    fig = go.Figure(
        [
            go.Bar(
                x=step, y=inputs, name="Number fed in", width=0.6,
                marker=dict(color="#cfc6c1"), hovertemplate="%{y:.2f}",
            ),
            go.Scatter(
                x=step, y=recalled, name=f"What the {name} recalls", mode="markers",
                marker=dict(size=10, color=ACCENT, line=dict(color=SURFACE, width=2)),
                hovertemplate="%{y:.2f}",
            ),
        ]
    )  # fmt: skip
    fig = base(fig, 270)
    fig.update_layout(
        hovermode="x unified",
        showlegend=True,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=INK)),
    )
    fig.update_xaxes(title="24 numbers, in the order they arrived", showticklabels=False)
    fig.update_yaxes(range=[-1.15, 1.15], tickvals=[-1, 0, 1])
    return fig


def sparkline(values, on):
    """A small SVG preview of a signal."""
    values = np.asarray(values, dtype=float)
    x = np.linspace(3, 157, len(values))
    y = 45 - 40 * (values - values.min()) / (values.max() - values.min())
    path = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 50"><polyline fill="none" '
        f'stroke="{ACCENT if on else "#7b8794"}" stroke-width="1.8" points="{path}"/></svg>'
    )
