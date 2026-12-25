"""Plotly figures shared by the app and downloadable experiment reports."""

import networkx as nx
import numpy as np
import plotly.graph_objects as go

from .topologies import graph

COLORS = ["#a03a6c", "#2f7fc4", "#a87000", "#182b41"]


def style(fig, title="", height=400):
    fig.update_layout(
        title=title,
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, Arial, sans-serif", color="#182b41"),
        margin=dict(l=35, r=25, t=85, b=40),
        colorway=COLORS,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
    )
    fig.update_xaxes(gridcolor="#e2d6cf")
    fig.update_yaxes(gridcolor="#e2d6cf")
    return fig


def network_figure(w):
    g = graph(w)
    pos = nx.circular_layout(g)
    fig = go.Figure()
    x, y = [], []
    edges = list(g.edges())
    total_edges = len(edges)
    if total_edges > 1200:
        indices = np.random.default_rng(0).choice(total_edges, 1200, replace=False)
        edges = [edges[i] for i in sorted(indices)]
    for source, target in edges:
        if source != target:
            x += [pos[source][0], pos[target][0], None]
            y += [pos[source][1], pos[target][1], None]
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            line=dict(color="#7b8794", width=1.4),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    # Arrowheads are annotations so orientation remains explicit in exported HTML.
    for source, target in edges[:300]:
        a, b = pos[source], pos[target]
        if source != target:
            fig.add_annotation(
                x=0.88 * b[0] + 0.12 * a[0],
                y=0.88 * b[1] + 0.12 * a[1],
                ax=0.62 * b[0] + 0.38 * a[0],
                ay=0.62 * b[1] + 0.38 * a[1],
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1,
                arrowwidth=1,
                arrowcolor="#7b8794",
            )
    nodes = list(g)
    labels = [
        f"Unit {i + 1}<br>in: {g.in_degree(i)} · out: {g.out_degree(i)}"
        f"<br>self-loop: {g.has_edge(i, i)}"
        for i in nodes
    ]
    fig.add_trace(
        go.Scatter(
            x=[pos[i][0] for i in nodes],
            y=[pos[i][1] for i in nodes],
            mode="markers",
            marker=dict(
                size=6 if len(g) > 40 else 12,
                color=["#a87000" if g.has_edge(i, i) else "#a03a6c" for i in nodes],
            ),
            text=labels,
            hoverinfo="text",
            showlegend=False,
        )
    )
    title = "Directed recurrent graph"
    if total_edges > 1200:
        title += f" · 1,200 of {total_edges:,} edges"
    style(fig, title, 460)
    fig.update_xaxes(visible=False, range=[-1.2, 1.2])
    fig.update_yaxes(visible=False, scaleanchor="x", range=[-1.2, 1.2])
    return fig


def matrix_figure(w, title="Recurrent weights · rows receive, columns send"):
    fig = go.Figure(go.Heatmap(z=w, colorscale="PuRd", colorbar=dict(thickness=10)))
    style(fig, title)
    # Row 1 at the top, as a matrix is written.
    fig.update_yaxes(autorange="reversed")
    return fig


def trajectory_figure(values, title="", labels=None, indices=None):
    fig = go.Figure()
    for i in range(values.shape[1]):
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(values)) if indices is None else indices,
                y=values[:, i],
                name=labels[i] if labels else f"Unit {i + 1}",
                mode="lines",
                line=dict(width=1.5),
            )
        )
    return style(fig, title)


def prediction_figure(result, channel=0):
    fig = go.Figure()
    for values, name, color in [
        (result.truth, "Observed", "#182b41"),
        (result.teacher, "Teacher-forced", "#a03a6c"),
        (result.autonomous, "Autonomous", "#a87000"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=result.target_indices,
                y=values[:, channel],
                name=name,
                line=dict(color=color, width=1.7),
            )
        )
    fig.update_xaxes(title="Target sample index")
    return style(fig, "Held-out predictions")
