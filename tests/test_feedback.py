import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from src.feedback import redact_feedback, save_feedback


class FeedbackTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "nested" / "feedback.csv"

    def read_rows(self):
        with self.path.open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    def test_redaction_removes_common_identifiers(self):
        message = redact_feedback("Send 123456 to test@example.com or https://demo.example/private")
        self.assertEqual(message, "Send [redacted] to [redacted] or [redacted]")

    def test_feedback_records_predicted_and_corrected_labels(self):
        save_feedback("Delivery update", "Suspicious", "Legitimate", "model", self.path)
        row = self.read_rows()[0]
        self.assertEqual(row["message"], "Delivery update")
        self.assertEqual(row["predicted_band"], "Suspicious")
        self.assertEqual(row["corrected_label"], "Legitimate")
        self.assertEqual(row["model_version"], "model")

    def test_append_writes_one_header(self):
        for message in ("Class update", "Parcel update"):
            save_feedback(message, "Suspicious", "Legitimate", "model", self.path)
        self.assertEqual([row["message"] for row in self.read_rows()], ["Class update", "Parcel update"])

    def test_same_label_does_not_write(self):
        with self.assertRaises(ValueError):
            save_feedback("Message", "Legitimate", "Legitimate", "model", self.path)
        self.assertFalse(self.path.exists())

    def test_blank_message_does_not_write(self):
        with self.assertRaises(ValueError):
            save_feedback(" ", "Suspicious", "Legitimate", "model", self.path)
        self.assertFalse(self.path.exists())

    def test_csv_formula_prefix_is_escaped(self):
        save_feedback("=A1", "Suspicious", "Legitimate", "model", self.path)
        self.assertEqual(self.read_rows()[0]["message"], "'=A1")
