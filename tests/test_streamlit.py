from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_sections_render_real_artifacts(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("VISIONROBUST_RUN", str(root / "runs" / "pilot"))
    app = AppTest.from_file(str(root / "app.py"), default_timeout=25).run()
    assert not app.exception
    assert len(app.metric) == 4
    for section, expected in (
        ("Interactive Vision Lab", "Predicted class"),
        ("Robustness Benchmark", "Robustness Benchmark"),
        ("Explainability Lab", "Predicted class"),
        ("Failure Analysis", "Failure Analysis"),
        ("Research Report", "Research Report"),
        ("Reproducibility", "Reproducibility"),
    ):
        app.radio[0].set_value(section).run()
        assert not app.exception, section
        if expected == "Predicted class":
            assert len(app.metric) == 4
            assert all(metric.label == expected and "%" in metric.value for metric in app.metric)
        else:
            assert any(header.value == expected for header in app.header)
