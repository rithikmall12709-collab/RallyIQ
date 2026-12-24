"""Streamlit startup smoke test; verifies the public app renders without an upload."""
from streamlit.testing.v1 import AppTest


def test_streamlit_app_starts_without_errors():
    app = AppTest.from_file("app.py", default_timeout=60).run()
    assert len(app.exception) == 0, [exception.message for exception in app.exception]
    assert any("RallyIQ" in title.value for title in app.title)
