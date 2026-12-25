"""Streamlit startup smoke test; verifies the public app renders without an upload."""
import unittest

from pathlib import Path

from streamlit.testing.v1 import AppTest


class StreamlitAppSmokeTests(unittest.TestCase):
    def test_app_starts_without_errors(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
        self.assertEqual(len(app.exception), 0, [exception.message for exception in app.exception])
        self.assertTrue(any("RallyIQ" in block.value for block in app.markdown))
        self.assertTrue(any("RallyIQ Coach Studio" in block.value for block in app.markdown))


if __name__ == "__main__":
    unittest.main()
