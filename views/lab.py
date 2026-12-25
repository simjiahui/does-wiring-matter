"""The full workbench. The scientific engine has no Streamlit dependency."""

import io
import json
from dataclasses import asdict, replace

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from reservoir_topology_lab.data import DATASETS, SETTINGS, generate
from reservoir_topology_lab.diagnostics import (
    attractor_diagnostics,
    forgetting,
    memory_capacity,
    state_geometry,
)
from reservoir_topology_lab.experiments import forecast
from reservoir_topology_lab.fair import horizon_experiment, matched, segments
from reservoir_topology_lab.plots import (
    matrix_figure,
    network_figure,
    prediction_figure,
    style,
    trajectory_figure,
)
from reservoir_topology_lab.topologies import NAMES, Config, graph_statistics, recurrent

PAGES = [
    "Topology Gallery",
    "Dynamics Explorer",
    "Forecasting and Attractor Reconstruction",
    "Architecture Comparison",
    "Mathematical Background",
]
with st.sidebar:
    st.markdown("### Reservoir Lab")
    st.caption("TOPOLOGY → DYNAMICS → PREDICTION")
    page = st.radio("Explore", PAGES, label_visibility="collapsed")
    st.divider()
    topology = st.selectbox(
        "Architecture", list(NAMES), index=2, format_func=lambda k: f"{k} · {NAMES[k]}"
    )
    mode = st.selectbox("Initialization mode", ["exploratory", "paper"])
    n = st.slider("Reservoir size", 6, 300, 60, step=6)
    seed = st.number_input("Random seed", min_value=0, max_value=1000000, value=17)
    with st.expander("Initialization parameters", expanded=mode == "exploratory"):
        weight = st.slider("Recurrent magnitude", 0.0, 1.5, 0.8, 0.05, disabled=mode == "paper")
        leak = st.slider("Leak rate", 0.05, 1.0, 0.8, 0.05, disabled=mode == "paper")
        scale = st.slider("Input magnitude", 0.01, 1.0, 0.3, 0.01, disabled=mode == "paper")
        bias = st.slider("Reservoir bias", 0.0, 1.0, 0.0, 0.1, disabled=mode == "paper")
        jump = st.number_input(
            "CJ jump stride", min_value=1, max_value=100, value=3, disabled=mode == "paper"
        )
        density = st.slider("Random connection probability", 0.01, 1.0, 0.1, 0.01)
        radius = st.slider("Random spectral radius", 0.0, 1.5, 0.9, 0.05)
    st.caption(
        "Paper mode fixes deterministic weights, input scaling, bias, leak and CJ stride. "
        "Size remains adjustable; this is not an exact replication of published experiments."
    )

config = Config(
    topology=topology,
    n=n,
    mode=mode,
    seed=int(seed),
    weight=weight,
    leak=leak,
    input_scale=scale,
    bias=bias,
    jump=int(jump),
    density=density,
    radius=radius,
)
st.markdown(
    '<div class="kicker">RESERVOIR TOPOLOGY LAB / SCIENTIFIC WORKBENCH</div>',
    unsafe_allow_html=True,
)
st.title(page)
DESCRIPTIONS = {
    PAGES[0]: (
        "Small wiring rules. Rich temporal behavior. "
        "Explore the structure behind eleven reservoir architectures."
    ),
    PAGES[1]: (
        "Follow how a fixed recurrent network transforms a signal "
        "into a high-dimensional state trajectory."
    ),
    PAGES[2]: (
        "Learn the next sample. Close the feedback loop. "
        "Inspect where forecasting and attractor geometry agree."
    ),
    PAGES[3]: (
        "Hold the data and evaluation protocol fixed. "
        "Compare the consequences of changing the recurrent architecture."
    ),
    PAGES[4]: "The equations, conventions, and experimental boundaries behind the laboratory.",
}
st.markdown(f'<div class="subtitle">{DESCRIPTIONS[page]}</div>', unsafe_allow_html=True)


def show(fig, key):
    st.plotly_chart(fig, width="stretch", key=key)
    st.download_button(
        "↓ Figure as interactive HTML",
        fig.to_html(include_plotlyjs=True),
        file_name=f"{key}.html",
        mime="text/html",
        key=f"download_{key}",
    )


def csv_bytes(values, header):
    buffer = io.StringIO()
    np.savetxt(buffer, values, delimiter=",", header=header, comments="")
    return buffer.getvalue()


@st.cache_data(show_spinner=False)
def cached_forecast(dataset, length, cfg, washout):
    return forecast(generate(dataset, length, cfg.seed), cfg, washout=washout)


try:
    w = recurrent(config)
    if page == PAGES[0]:
        stats = graph_statistics(w)
        cols = st.columns(4)
        for col, (label, value) in zip(
            cols,
            [
                ("Units", n),
                ("Recurrent edges", stats["edges"]),
                ("Spectral radius", f"{stats['spectral_radius']:.3f}"),
                ("Strong components", stats["strong_components"]),
            ],
        ):
            col.metric(label, value)
        a, b = st.columns([1.1, 1])
        with a:
            show(network_figure(w), "network")
            st.caption(
                "Arrowheads show source → target. Amber nodes have self-loops. "
                "Hover nodes for directed degrees. Dense graphs display up to 1,200 seeded edges "
                "and 300 arrowheads; the matrix and statistics always include every edge."
            )
        with b:
            show(matrix_figure(w), "matrix")
        st.subheader("Architecture atlas")
        st.dataframe(
            [
                {
                    "Code": k,
                    "Architecture": v,
                    "Edges at current N": int(
                        np.count_nonzero(recurrent(Config(topology=k, n=n, mode="paper")))
                    ),
                }
                for k, v in NAMES.items()
                if k != "Random"
            ],
            hide_index=True,
            width="stretch",
        )
        with st.expander("Graph statistics and experiment settings"):
            st.json(stats)
            st.json(config.resolved())
        st.download_button(
            "↓ Recurrent matrix CSV",
            csv_bytes(w, ",".join(f"source_{i + 1}" for i in range(n))),
            "recurrent_matrix.csv",
        )
    elif page == PAGES[1]:
        from reservoir_topology_lab.esn import ESN

        signal = generate("Noisy sine", 900, int(seed))
        model = ESN(config, 1)
        states = model.collect(signal)
        st.caption("Input: seeded noisy sine · 900 steps · first 100 states discarded for analysis")
        show(
            trajectory_figure(states[100:, :5], "Reservoir trajectories · first five units"),
            "states",
        )
        geometry = state_geometry(states[100:])
        distance = forgetting(config, signal[:250])
        a, b = st.columns(2)
        a.metric("Effective state dimension", f"{geometry['effective_dimension']:.2f}")
        b.metric("Final initial-state distance", f"{distance[-1]:.2e}")
        st.caption(
            "Participation ratio uses centered states; it is a state-space statistic, "
            "not a graph property or fractal dimension. Forgetting uses the same input "
            "from initial states ±0.5; it is not a universal ESP proof."
        )
        a, b = st.columns(2)
        with a:
            show(matrix_figure(geometry["covariance"], "Centered state covariance"), "covariance")
        with b:
            fig = style(
                go.Figure(go.Scatter(y=geometry["singular_values"], mode="lines+markers")),
                "Singular spectrum of centered states",
            )
            fig.update_xaxes(title="Singular-value index")
            fig.update_yaxes(title="Singular value", type="log")
            show(fig, "singular_spectrum")
        fig = style(
            go.Figure(go.Scatter(y=np.maximum(distance, 1e-16), mode="lines")),
            "Empirical initial-condition forgetting",
        )
        fig.update_yaxes(type="log", title="State distance (display floor 10⁻¹⁶)")
        fig.update_xaxes(title="Driven steps")
        show(fig, "forgetting")
        st.subheader("Linear memory capacity")
        st.caption(
            "Independent iid uniform input · 2,400 samples · first 60% fits readouts · "
            "last 40% evaluates squared Pearson correlation for delays 1–20."
        )
        if st.button("Measure memory capacity", type="primary"):
            mc = memory_capacity(config)
            st.metric("Sum of held-out delay scores", f"{mc['total']:.3f}")
            fig = style(go.Figure(go.Bar(x=mc["delays"], y=mc["scores"])), "Held-out memory curve")
            fig.update_xaxes(title="Input delay k")
            fig.update_yaxes(title="Squared Pearson correlation", range=[0, 1])
            show(fig, "memory")
            st.download_button(
                "↓ Memory curve CSV",
                csv_bytes(
                    np.column_stack([mc["delays"], mc["scores"]]), "delay,squared_correlation"
                ),
                "memory.csv",
            )
        st.download_button(
            "↓ State trajectory CSV",
            csv_bytes(states, ",".join(f"unit_{i + 1}" for i in range(n))),
            "states.csv",
        )
    elif page == PAGES[2]:
        a, b, c = st.columns(3)
        dataset = a.selectbox("Dataset", DATASETS)
        length = b.select_slider("Series length", [800, 1600, 3200, 6400], value=1600)
        washout = c.slider("Training washout", 10, 200, 50, 10)
        st.caption(SETTINGS[dataset])
        st.caption(
            "Chronological 60/20/20 split · training-only scaling · validation-selected ridge · "
            "NRMSE normalized by training channel standard deviations. "
            "Paper mode uses the Table I ridge grid; exploratory mode uses 10⁻⁸, 10⁻⁶, 10⁻⁴."
        )
        with st.spinner("Fitting reservoir and evaluating held-out forecasts…"):
            result = cached_forecast(dataset, length, config, washout)
        cols = st.columns(3)
        for col, metric in zip(cols, ["NRMSE", "RMSE", "MAE"]):
            col.metric(f"Teacher-forced {metric}", f"{result.teacher_metrics[metric]:.4f}")
        channel = st.selectbox(
            "Observed channel",
            list(range(result.truth.shape[1])),
            format_func=lambda i: f"Channel {i + 1}",
        )
        show(prediction_figure(result, channel), "forecast")
        st.write("Autonomous forecast errors", result.autonomous_metrics)
        st.caption(
            "Autonomous mode starts from the final observed validation sample and "
            "feeds predictions back. Pointwise error can grow rapidly in chaotic systems."
        )
        st.subheader("Autonomous reconstruction diagnostics")
        burn = st.slider(
            "Discard autonomous transient (diagnostics only)", 0, max(0, len(result.truth) // 3), 0
        )
        diagnostic = attractor_diagnostics(
            result.truth[burn:], result.autonomous[burn:], result.scaler_scale, int(seed)
        )
        st.dataframe([diagnostic], hide_index=True, width="stretch")
        st.caption(
            "Cloud distance: symmetric nearest-neighbor mean, at most 600 seeded samples. "
            "Marginal Wasserstein, mean/std and cloud errors use training standard deviations. "
            "These are finite-sample diagnostics, not correlation-dimension estimates. "
            "Constant trajectories have undefined lag correlation (NaN)."
        )
        if result.truth.shape[1] == 3:
            fig = go.Figure()
            for values, label, color in [
                (result.truth[burn:], "Observed", "#182b41"),
                (result.autonomous[burn:], "Autonomous", "#a03a6c"),
            ]:
                fig.add_trace(
                    go.Scatter3d(
                        x=values[:, 0],
                        y=values[:, 1],
                        z=values[:, 2],
                        mode="lines",
                        name=label,
                        line=dict(color=color, width=3),
                        opacity=0.8,
                    )
                )
            fig.update_layout(scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z"))
            show(style(fig, "Attractor phase space", 520), "attractor")
        else:
            st.caption(
                "Scalar phase portrait uses delay coordinates (y[t], y[t−10]); "
                "it is a visualization, not an estimated embedding dimension."
            )
            fig = go.Figure()
            for values, label in [
                (result.truth[burn:, 0], "Observed"),
                (result.autonomous[burn:, 0], "Autonomous"),
            ]:
                fig.add_trace(go.Scatter(x=values[10:], y=values[:-10], mode="lines", name=label))
            show(style(fig, "Scalar delay portrait · lag 10"), "delay_portrait")
        st.dataframe(result.validation, hide_index=True)
        st.caption(
            f"Selected β = {result.beta:g}; test targets begin at index {result.validation_end}."
        )
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer,
            truth=result.truth,
            teacher=result.teacher,
            autonomous=result.autonomous,
            target_indices=result.target_indices,
            config=json.dumps(config.resolved()),
            dataset=dataset,
            integration=SETTINGS[dataset],
            raw_series=generate(dataset, length, int(seed)),
            training_states=result.states,
            scaler_mean=result.scaler_mean,
            scaler_scale=result.scaler_scale,
            train_end=result.train_end,
            validation_end=result.validation_end,
            validation=json.dumps(result.validation),
            teacher_metrics=json.dumps(result.teacher_metrics),
            autonomous_metrics=json.dumps(result.autonomous_metrics),
            beta=result.beta,
        )
        st.download_button("↓ Experiment data (NPZ)", buffer.getvalue(), "forecast.npz")
    elif page == PAGES[3]:
        dataset = st.selectbox("Benchmark dataset", DATASETS)
        selected = st.multiselect(
            "Architectures", list(NAMES), default=["DL", "SC", "CJ", "Random"]
        )
        repeats = st.select_slider("Repeats", [1, 3, 5], value=3)
        match = st.checkbox(
            f"Match feedback strength (spectral radius {radius:g}, from the sidebar)",
            value=True,
            disabled=mode == "paper",
            help="Without this, one shared connection magnitude gives the architectures "
            "very different overall feedback, so differences are not due to wiring alone.",
        )
        match = match and mode == "exploratory"
        st.caption(
            "Each repeat uses a different stretch of 1,600 samples, shared by every architecture, "
            "and redraws the random reservoir. All use the same split, size and washout. "
            "DL and FC have no loops, so matching sets their connection magnitude instead. "
            "The linear baseline predicts from up to 60 past values without a reservoir. "
            "Paper mode varies the full initialization recipe. "
            "This is a controlled demo, not an optimized ranking or replication of the paper."
        )
        if st.button("Run controlled comparison", type="primary"):
            records = []
            progress = st.progress(0.0)
            series = segments(dataset, 1600, repeats, int(seed))
            for i, kind in enumerate(selected):
                for repeat in range(repeats):
                    cfg = replace(config, topology=kind, seed=int(seed) + repeat)
                    try:
                        cfg = matched(cfg, radius) if match else cfg
                        result = forecast(series[repeat], cfg)
                        records.append(
                            {
                                "Architecture": kind,
                                "seed": cfg.seed,
                                **result.teacher_metrics,
                                "autonomous_NRMSE": result.autonomous_metrics["NRMSE"],
                                "selected_beta": result.beta,
                                "effective_dimension": state_geometry(result.states[50:])[
                                    "effective_dimension"
                                ],
                                "status": "completed",
                            }
                        )
                    except ValueError as exc:
                        records.append({"Architecture": kind, "seed": cfg.seed, "status": str(exc)})
                progress.progress((i + 1) / len(selected))
            for repeat in range(repeats):
                baseline = horizon_experiment(series[repeat], (), (1,))[1]["errors"]["Linear"]
                records.append(
                    {
                        "Architecture": "Linear baseline",
                        "seed": int(seed) + repeat,
                        "NRMSE": baseline,
                        "status": "completed",
                    }
                )
            st.session_state["comparison"] = {
                "records": records,
                "config": config.resolved(),
                "matched_feedback": radius if match else None,
                "dataset": dataset,
            }
        if "comparison" in st.session_state:
            report = st.session_state["comparison"]
            st.caption(
                f"Saved comparison · {report['dataset']} · feedback matched to: "
                f"{report['matched_feedback'] or 'not matched'} · "
                f"sidebar settings: {json.dumps(report['config'])}"
            )
            records = report["records"]
            st.dataframe(records, hide_index=True, width="stretch")
            successful = [r for r in records if r["status"] == "completed"]
            if successful:
                names = list(dict.fromkeys(r["Architecture"] for r in successful))
                means = [
                    np.mean([r["NRMSE"] for r in successful if r["Architecture"] == k])
                    for k in names
                ]
                spread = [
                    np.std([r["NRMSE"] for r in successful if r["Architecture"] == k])
                    for k in names
                ]
                fig = go.Figure(go.Bar(x=names, y=means, error_y=dict(type="data", array=spread)))
                fig.update_yaxes(title="Teacher-forced NRMSE (mean ± SD over repeats)")
                show(style(fig, "Controlled forecast comparison"), "comparison")
            st.download_button(
                "↓ Benchmark report JSON", json.dumps(report, indent=2), "comparison.json"
            )
    else:
        st.latex(r"x_t=(1-\alpha)x_{t-1}+\alpha\tanh(Wx_{t-1}+W_{in}u_t+b)")
        st.latex(r"B=\operatorname{argmin}_B\;\|XB-Y\|_F^2+\beta\|B\|_F^2")
        st.markdown("""**Matrix convention.** `W[target, source]` is an edge from source to target.
        DL is a subdiagonal path. FC contains only second-subdiagonal skip links.
        SLFC adds diagonal self-loops to FC. SLDB adds the ordinary subdiagonal path.

        **Paper mode.** Deterministic edges 0.1, input weights ±0.01 with odd π digits
        negative, bias 1, leak 1. The paper uses N=300. CJ uses the Julia library's
        default stride-3 jump chain. SLDB and SLFB follow the paper when code differs.

        **Echo state property.** A spectral radius below one is not a universal
        guarantee. Nilpotent matrices have radius zero and cannot be normalized to
        a positive spectral radius. Empirical forgetting is an input-dependent test.

        **State geometry.** For centered states Xc, C=XcᵀXc/(T−1). The
        participation ratio is (tr C)²/tr(C²). A zero covariance has effective
        dimension zero by convention. Singular values are computed after centering.

        **Memory.** Linear memory uses past iid input targets and held-out squared
        Pearson correlations. A finite-sample sum is not an exact theoretical capacity.

        **Forecasting.** Each state after observing y[t] predicts y[t+1]. The first
        60% of observations fit scaling and readouts. Validation chooses β from
        {10⁻⁸,10⁻⁶,10⁻⁴} in exploratory mode. Paper mode uses Table I's
        10⁻¹…10⁻¹⁷ for deterministic networks and {0,10⁻¹…10⁻¹⁰} for random ESNs.
        Test data never fit parameters. Teacher-forced mode receives
        observed past test samples; autonomous mode receives only its own predictions.
        NARMA10 here is output-only next-sample prediction; it is not the standard
        exogenous-input NARMA benchmark, which would require the driving u sequence.

        **Attractors.** Marginal distribution, cloud geometry and lag correlation
        diagnostics complement short-term errors. No reliable correlation-dimension
        estimator is included. A good one-step forecast does not establish climate fidelity.

        **Reference.** [Martinuzzi (2025), Chaos 35, 091108](https://doi.org/10.1063/5.0288751).
        See the repository's implementation audit for conventions and limitations.
        This app demonstrates the methods; it does not reproduce the paper's 91-system benchmark.
        """)
    st.divider()
    st.caption(
        "RESERVOIR TOPOLOGY LAB · v0.1.0 · Reproducible by construction · "
        "Paper-first definitions, explicitly documented conventions"
    )
    st.download_button(
        "↓ Configuration JSON",
        json.dumps({"requested": asdict(config), "resolved": config.resolved()}, indent=2),
        "configuration.json",
    )
except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
    st.error(f"This configuration could not be evaluated: {exc}")
    st.caption(
        "Try a larger random reservoir or connection probability if its spectral radius is zero."
    )
