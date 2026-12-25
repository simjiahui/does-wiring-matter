import json
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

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
    for kind in ["DL", "CJ", "Random", "SC"]:
        app.button_group[0].set_value(kind).run()
        assert not app.exception, kind
    for horizon in [1, 5, 10, 20]:
        app.button_group[1].set_value(horizon).run()
        assert not app.exception, horizon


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
    one, far = (study["prediction"][h]["errors"] for h in ("1", "20"))
    kinds = ["DL", "SC", "CJ", "Random"]
    assert all(np.median(one["Linear"]) <= np.median(one[k]) for k in kinds)
    assert all(r < s for r, s in zip(far["Random"], far["SC"]))
    for h in ("5", "10", "20"):
        errors = study["prediction"][h]["errors"]
        assert all(np.median(errors["Linear"]) > np.median(errors[k]) for k in kinds)
