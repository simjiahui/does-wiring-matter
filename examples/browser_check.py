"""Local browser acceptance checks and real screenshots (requires Chromium)."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
BASE = os.environ.get("APP_URL", "http://127.0.0.1:8501")
with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=os.environ.get("CHROMIUM_PATH", "/usr/bin/chromium"),
        headless=True,
        args=["--no-sandbox", "--disable-dev-shm-usage"],
    )
    page = browser.new_page(viewport={"width": 1280, "height": 4600}, device_scale_factor=1)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    response = page.goto(BASE, wait_until="networkidle")
    assert response.status == 200
    page.get_by_role("heading", name="Does wiring matter?", exact=True).wait_for()
    page.get_by_role("heading", name="So, does it matter?", exact=True).wait_for()
    page.wait_for_function("document.querySelectorAll('.js-plotly-plot').length === 5")
    drawn = "[...document.querySelectorAll('.stage img')].filter(e => e.naturalWidth > 0).length"
    assert page.evaluate(drawn) == 3, "diagram drawings missing"
    assert page.evaluate(drawn.replace(".stage", ".signals")) == 5, "signal previews missing"
    colors = (
        "[...document.querySelector('.js-plotly-plot')"
        ".querySelectorAll('.scatterlayer path.point')].map(e => e.style.fill).join()"
    )
    before = page.evaluate(colors)
    page.locator(".updatemenu-button").first.click()
    page.wait_for_timeout(1300)
    assert page.evaluate(colors) != before, "pulse did not move"
    page.screenshot(path=str(OUT / "explainer.png"), animations="disabled")
    page.set_viewport_size({"width": 1512, "height": 1100})
    page.goto(BASE + "/lab", wait_until="networkidle")
    page.get_by_role("heading", name="Topology Gallery", exact=True).wait_for()
    page.locator('[data-testid="stPlotlyChart"]').first.wait_for()
    page.screenshot(path=str(OUT / "app_topology.png"), full_page=True, animations="disabled")
    with page.expect_download() as pending:
        page.get_by_role("button", name="↓ Configuration JSON", exact=True).click()
    settings = json.loads(Path(pending.value.path()).read_text())
    assert settings["resolved"]["topology"] == "SC"
    page.get_by_text("Dynamics Explorer", exact=True).click()
    page.get_by_role("heading", name="Dynamics Explorer", exact=True).wait_for()
    page.get_by_role("button", name="Measure memory capacity", exact=True).wait_for()
    page.screenshot(path=str(OUT / "app_dynamics.png"), full_page=True, animations="disabled")
    page.get_by_text("Forecasting and Attractor Reconstruction", exact=True).click()
    page.get_by_role(
        "heading", name="Forecasting and Attractor Reconstruction", exact=True
    ).wait_for()
    page.get_by_text("Autonomous reconstruction diagnostics", exact=True).wait_for()
    page.screenshot(path=str(OUT / "app_forecast.png"), full_page=True, animations="disabled")
    with page.expect_download() as pending:
        page.get_by_role("button", name="↓ Experiment data (NPZ)", exact=True).click()
    downloaded = Path(tempfile.gettempdir()) / "reservoir-browser-forecast.npz"
    pending.value.save_as(downloaded)
    with np.load(downloaded, allow_pickle=False) as data:
        assert data["raw_series"].shape == (1600, 1)
        assert data["truth"].shape == data["autonomous"].shape == (320, 1)
        assert data["target_indices"][0] == 1280
        assert int(data["train_end"]) == 960
    page.get_by_text("Architecture Comparison", exact=True).click()
    page.get_by_role("button", name="Run controlled comparison").click()
    page.get_by_text("Controlled forecast comparison", exact=False).first.wait_for(timeout=60000)
    page.screenshot(path=str(OUT / "app_comparison.png"), full_page=True, animations="disabled")
    page.get_by_text("Topology Gallery", exact=True).click()
    page.get_by_role("heading", name="Topology Gallery", exact=True).wait_for()
    mobile = browser.new_page(
        viewport={"width": 390, "height": 6400},
        device_scale_factor=1,
        is_mobile=True,
        has_touch=True,
    )
    mobile.goto(BASE, wait_until="networkidle")
    mobile.get_by_role("heading", name="So, does it matter?", exact=True).wait_for()
    mobile.wait_for_function("document.querySelectorAll('.js-plotly-plot').length === 5")
    overflow = "document.documentElement.scrollWidth - document.documentElement.clientWidth"
    assert mobile.evaluate(overflow) <= 0
    mobile.evaluate("document.fonts.ready")
    mobile.screenshot(path=str(OUT / "explainer_mobile.png"), full_page=True, animations="disabled")
    assert mobile.locator('[data-testid="stException"]').count() == 0
    assert not errors, errors
    assert page.locator('[data-testid="stException"]').count() == 0
    (OUT / "browser_validation.json").write_text(
        json.dumps(
            {
                "http_status": response.status,
                "javascript_errors": errors,
                "checks": [
                    "explainer and pulse animation",
                    "gallery",
                    "dynamics",
                    "forecast",
                    "comparison button",
                    "mobile viewport",
                    "configuration JSON download",
                    "forecast NPZ download and contents",
                ],
                "browser": browser.version,
                "screenshots": [
                    "explainer.png",
                    "app_topology.png",
                    "app_dynamics.png",
                    "app_forecast.png",
                    "app_comparison.png",
                    "explainer_mobile.png",
                ],
            },
            indent=2,
        )
    )
    browser.close()
print("Browser checks passed; six screenshots captured")
