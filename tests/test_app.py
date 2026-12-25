import json
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from reservoir_topology_lab.explainer_text import NAMES, SIGNALS, prediction_sentence

ROOT = Path(__file__).resolve().parents[1]


def test_default_and_pages():
    app = AppTest.from_file(str(ROOT / "views" / "lab.py"), default_timeout=60).run()
    assert not app.exception
    assert len(app.metric) == 4
    for page in [
        "Dynamics Explorer",
        "Forecasting and Attractor Reconstruction",
        "Architecture Comparison",
        "Mathematical Background",
    ]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page


def test_interaction_memory_comparison_paper_and_chaos():
    app = AppTest.from_file(str(ROOT / "views" / "lab.py"), default_timeout=90).run()
    app.sidebar.selectbox[1].set_value("paper").run()
    app.sidebar.selectbox[0].set_value("SLDB").run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Dynamics Explorer").run()
    next(b for b in app.button if b.label == "Measure memory capacity").click().run()
    assert not app.exception
    assert any(m.label == "Sum of held-out delay scores" for m in app.metric)
    app.sidebar.radio[0].set_value("Architecture Comparison").run()
    next(b for b in app.button if b.label == "Run controlled comparison").click().run()
    assert not app.exception
    assert len(app.session_state["comparison"]["records"]) == 5 * 3
    assert all(r["status"] == "completed" for r in app.session_state["comparison"]["records"])
    app.sidebar.radio[0].set_value("Forecasting and Attractor Reconstruction").run()
    next(s for s in app.selectbox if s.label == "Dataset").set_value("Lorenz").run()
    assert not app.exception
    assert not app.error


def test_explainer_every_choice():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.title[0].value == "Does wiring matter?"
    # Controls in page order: wiring, recall delay, signal, prediction horizon.
    for index, options in enumerate(
        [["DL", "CJ", "Random", "SC"], [1, 5, 30, 15], list(SIGNALS), [1, 5, 10, 20]]
    ):
        for option in options:
            app.button_group[index].set_value(option).run()
            assert not app.exception, option


def test_exploratory_comparison_matches_feedback():
    app = AppTest.from_file(str(ROOT / "views" / "lab.py"), default_timeout=90).run()
    app.sidebar.radio[0].set_value("Architecture Comparison").run()
    next(b for b in app.button if b.label == "Run controlled comparison").click().run()
    assert not app.exception
    report = app.session_state["comparison"]
    assert report["matched_feedback"] == 0.9
    deterministic = [r["NRMSE"] for r in report["records"] if r["Architecture"] == "SC"]
    assert len(set(deterministic)) == 3  # repeats use different data


def test_explainer_claims_hold_in_saved_study():
    """The page states these in words, so the committed data must support them."""
    study = json.loads((ROOT / "data" / "explainer.json").read_text(encoding="utf-8"))
    checks = study["memory_checks"]
    assert len(checks) == 36 and all(c["SC"] > c["Random"] for c in checks)
    assert set(study["prediction"]) == set(SIGNALS)

    def medians(signal, horizon):
        errors = study["prediction"][signal][horizon]["errors"]
        return {k: np.median(errors[k]) for k in (*NAMES, "Linear")}

    for signal in ("Mackey–Glass", "Lorenz", "Rössler"):
        for horizon in ("5", "10", "20"):
            m = medians(signal, horizon)
            assert min(m, key=m.get) in ("Random", "CJ") and max(m, key=m.get) == "Linear"
    for horizon in ("1", "5", "10", "20"):
        m = medians("Noisy sine", horizon)
        assert min(m, key=m.get) == "Linear"
    for horizon in ("10", "20"):
        assert min(medians("NARMA10", horizon).values()) > 0.9


def test_prediction_sentence_cases():
    def errors(linear, line, ring, shortcuts, random, spread=0.0):
        noise = spread * np.array([1, -1] * 10)
        values = dict(Linear=linear, DL=line, SC=ring, CJ=shortcuts, Random=random)
        return {k: list(v + noise * (k == "Random")) for k, v in values.items()}

    say = prediction_sentence
    assert "nothing works" in say("SC", 20, errors(1.0, 1.0, 1.0, 1.0, 1.0))
    assert "struggles" in say("SC", 1, errors(0.7, 0.7, 0.7, 0.7, 0.7))
    assert "don’t need" in say("SC", 5, errors(0.05, 0.06, 0.06, 0.06, 0.06))
    assert "about the same as" in say("CJ", 1, errors(0.0458, 0.05, 0.05, 0.0461, 0.05))
    won = say("SC", 5, errors(0.4, 0.2, 0.2, 0.2, 0.1))
    assert "2.0 times that of the ring" in won and "random network does best" in won
    assert "does best of the four" in say("Random", 5, errors(0.4, 0.2, 0.2, 0.2, 0.1))
    assert "too close" in say("SC", 5, errors(0.4, 0.3, 0.3, 0.2, 0.199, spread=0.01))


def test_result_sentences_match_the_numbers():
    from reservoir_topology_lab.explainer_text import memory_sentence, memory_totals

    study = json.loads((ROOT / "data" / "explainer.json").read_text(encoding="utf-8"))
    for feedback in ("0.5", "0.6", "0.7", "0.8", "0.9"):
        totals = memory_totals({k: v[feedback] for k, v in study["memory"].items()})
        assert "remembers longest" in memory_sentence("SC", totals)
        assert "almost as long as the ring" in memory_sentence("DL", totals)
        assert "forgets sooner than the ring" in memory_sentence("Random", totals)
        assert totals["CJ"] < totals["SC"]
        # Every wiring must be shown recalling the same inputs.
        inputs = [study["recall"][k][feedback]["inputs"] for k in study["recall"]]
        assert all(i == inputs[0] and len(i) == 24 for i in inputs)
    assert "remembers longest" not in memory_sentence("DL", totals)


def test_recall_examples_agree_with_the_memory_curves():
    study = json.loads((ROOT / "data" / "explainer.json").read_text(encoding="utf-8"))
    example = study["recall"]["SC"]["0.9"]
    errors = [
        np.mean(np.subtract(example["inputs"], example["recalled"][k]) ** 2)
        for k in ("1", "5", "15", "30")
    ]
    assert errors[0] < 0.01 and errors[-1] == max(errors)
