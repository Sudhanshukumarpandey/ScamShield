import csv
import re
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock


FEEDBACK_PATH = Path(__file__).resolve().parents[1] / "data" / "feedback.csv"
LABELS = ("Legitimate", "Suspicious", "Potential Scam", "Insufficient information")
_LOCK = Lock()
_HEADER = ("timestamp_utc", "message", "predicted_band", "corrected_label", "model_version")
_PRIVATE = re.compile(
    r"https?://[^\s<>]+|www\.[^\s<>]+|[\w.+-]+@[\w.-]+\.\w+|"
    r"(?<!\w)\+?\d(?:[\s.-]?\d){3,}(?!\w)",
    re.IGNORECASE,
)


def redact_feedback(text: str) -> str:
    """Suggest a review copy with common links, emails and numeric identifiers removed."""
    return _PRIVATE.sub("[redacted]", text)


def save_feedback(
    message: str, predicted: str, corrected: str, model_version: str, path: Path = FEEDBACK_PATH
) -> None:
    """Append one explicitly submitted correction to the local feedback file."""
    message = redact_feedback(message).strip()
    if not message or predicted not in LABELS or corrected not in LABELS or predicted == corrected:
        raise ValueError("Provide a message and choose a different verdict.")
    if message.startswith(("=", "+", "-", "@")):
        message = "'" + message
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            if file.tell() == 0:
                writer.writerow(_HEADER)
            writer.writerow((datetime.now(timezone.utc).isoformat(), message, predicted, corrected, model_version))
