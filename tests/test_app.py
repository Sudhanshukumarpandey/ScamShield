import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"


class AppTests(TestCase):
    def start_analysis(self):
        app = AppTest.from_file(str(APP)).run()
        app.sidebar.radio[0].set_value("🔍 Analyze Message").run()
        self.assertFalse(app.exception)
        return app

    def test_example_renders_both_evidence_panels_and_highlight(self):
        app = self.start_analysis()
        app.selectbox[0].set_value("UPI refund request").run()
        self.assertIn("UPI PIN", app.text_area[0].value)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        content = [item.value for item in app.markdown]
        self.assertTrue(any("What the model noticed" in item for item in content))
        self.assertTrue(any("What the rules found" in item for item in content))
        self.assertTrue(any("<mark>enter your UPI PIN</mark>" in item for item in content))

    def test_feedback_survives_the_streamlit_rerun(self):
        with TemporaryDirectory() as directory, patch("src.feedback.FEEDBACK_PATH", Path(directory) / "feedback.csv"):
            app = self.start_analysis()
            app.text_area[0].set_value("Your parcel was delivered. Reference 123456.").run()
            app.button[0].click().run()
            self.assertEqual(app.get("button")[-1].label, "Save correction")
            app.get("button")[-1].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("Feedback saved." in item.value for item in app.success))
            with (Path(directory) / "feedback.csv").open(encoding="utf-8", newline="") as file:
                row = next(csv.DictReader(file))
            self.assertEqual(row["message"], "Your parcel was delivered. Reference [redacted].")
            self.assertNotEqual(row["predicted_band"], row["corrected_label"])

    def test_unrecognized_text_does_not_display_a_risk_score(self):
        app = self.start_analysis()
        app.text_area[0].set_value("!!!").run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Insufficient information" in item.value for item in app.subheader))
        self.assertFalse(app.get("progress"))
