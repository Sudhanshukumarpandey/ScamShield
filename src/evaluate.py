import argparse
from collections.abc import Sequence
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from split_data import ROOT, SEED, SPLIT_DIR
from src.predictor import ScamShieldPredictor
from src.train import make_logistic_regression, make_vectorizer


REPORT_DIR = ROOT / "reports"
ML_CUTOFF = 50.0


def summarize(labels: Sequence[int], scores: list[float], cutoff: float) -> dict:
    """Measure positive-class performance for a fixed cutoff and score ranking."""
    predicted = [int(score >= cutoff) for score in scores]
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, average="binary", zero_division=0
    )
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    return {
        "cutoff": cutoff,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pr_auc_average_precision": float(average_precision_score(labels, scores)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def evaluate_baseline(split_dir: Path = SPLIT_DIR, report_dir: Path = REPORT_DIR) -> pd.DataFrame:
    """Refit the original ML recipe on train and evaluate all three systems on test."""
    splits = {
        name: pd.read_csv(split_dir / f"{name}.csv", keep_default_na=False)
        for name in ("train", "val", "test")
    }
    seen_messages: set[str] = set()
    for name, rows in splits.items():
        keys = set(rows["processed_message"])
        if len(keys) != len(rows) or keys & seen_messages:
            raise ValueError(f"Duplicate normalized messages found in split {name}.")
        seen_messages.update(keys)

    training = splits["train"]
    testing = splits["test"]
    vectorizer = make_vectorizer()
    training_features = vectorizer.fit_transform(training["processed_message"])
    model = make_logistic_regression()
    model.fit(training_features, training["label_encoded"])

    # Run the actual app prediction path with a separately fitted baseline model.
    with TemporaryDirectory(prefix="scamshield-baseline-") as directory:
        model_dir = Path(directory)
        joblib.dump(model, model_dir / "scam_model.pkl")
        joblib.dump(vectorizer, model_dir / "tfidf_vectorizer.pkl")
        predictor = ScamShieldPredictor(model_dir=model_dir, legacy_rules=True)
        scores = [predictor.analyze(message)["risk_report"] for message in testing["message"]]

    cutoff = predictor.risk_engine.high_threshold
    variants = {
        "ML only": ([row["ml_percentage"] for row in scores], ML_CUTOFF),
        "Rules only": ([row["rules_normalized"] for row in scores], cutoff),
        "Hybrid": ([row["risk_score"] for row in scores], cutoff),
    }
    comparison = pd.DataFrame(
        {"system": name, **summarize(testing["label_encoded"].tolist(), values, threshold)}
        for name, (values, threshold) in variants.items()
    )
    report = {
        "dataset": "Existing UCI SMS Spam Collection",
        "positive_label": "spam",
        "negative_label": "ham",
        "scope": "SMS spam baseline. Scam-specific labels are unavailable.",
        "pr_auc_method": "Scikit-learn average precision from the scores before thresholding.",
        "cutoff_policy": "ML uses 50%. Rules use 65/100. Hybrid counts Potential Scam as positive.",
        "confusion_matrix_order": [
            ["true negative", "false positive"], ["false negative", "true positive"]
        ],
        "seed": SEED,
        "scikit_learn_version": sklearn.__version__,
        "split_counts": {name: len(rows) for name, rows in splits.items()},
        "test_spam_count": int(testing["label_encoded"].sum()),
        "hybrid_verdict_counts": pd.crosstab(
            testing["label"], [row["verdict"] for row in scores]
        ).to_dict(orient="index"),
        "systems": {
            row["system"]: {
                **row,
                "confusion_matrix": [[row["tn"], row["fp"]], [row["fn"], row["tp"]]],
            }
            for row in comparison.to_dict(orient="records")
        },
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(report_dir / "ablation_table.csv", index=False, lineterminator="\n")
    (report_dir / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare the three original ScamShield systems.")
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
    print(evaluate_baseline(args.split_dir, args.report_dir).to_string(index=False))
