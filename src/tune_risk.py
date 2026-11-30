import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from split_data import ROOT, SEED
from src.evaluate import summarize
from src.feedback import redact_feedback
from src.indicators import RULES_PATH
from src.predictor import ScamShieldPredictor
from src.risk_engine import RiskEngine
from src.scam_data import CHALLENGE_PATH, prepare_scam_data
from src.train_scam import MODEL_DIR


TEMPLATE = ROOT / "config" / "risk.yaml"
TUNED_CONFIG = ROOT / "config" / "risk_tuned.yaml"
REPORT_DIR = ROOT / "reports" / "phase3"
RECALL_TARGET = 0.90
PROTECTED = re.compile(r"bank|otp|transaction|delivery|courier", re.I)


@dataclass
class Scores:
    labels: np.ndarray
    ml: np.ndarray
    rules: np.ndarray
    rule_matches: list[dict]
    protected: np.ndarray
    has_evidence: np.ndarray


def score_rows(predictor: ScamShieldPredictor, rows: pd.DataFrame) -> Scores:
    """Collect both branch scores through the same predictor used by the app."""
    results = [predictor.analyze(message) for message in rows["text"]]
    labels = rows["label"].eq("scam").to_numpy()
    protected = (rows["category"] + " " + rows["text"]).str.contains(PROTECTED).to_numpy()
    return Scores(
        labels, np.array([item["ml_probability"] for item in results]),
        np.array([item["risk_report"]["rules_normalized"] for item in results]),
        [item["rule_results"] for item in results],
        protected & ~labels,
        np.array([item["risk_report"]["risk_score"] is not None for item in results]),
    )


def fit_calibration(scores: Scores) -> tuple[np.ndarray, dict | None, dict]:
    """Compare raw and cross-fitted sigmoid probabilities on validation only."""
    if min(int(scores.labels.sum()), int((~scores.labels).sum())) < 3:
        raise ValueError("Calibration needs at least three validation messages of each label.")
    probabilities = np.clip(scores.ml, 1e-6, 1 - 1e-6)
    log_odds = np.log(probabilities / (1 - probabilities)).reshape(-1, 1)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    model = LogisticRegression(C=1000)
    calibrated = cross_val_predict(model, log_odds, scores.labels, cv=cv, method="predict_proba")[:, 1]
    before = float(brier_score_loss(scores.labels, scores.ml))
    after = float(brier_score_loss(scores.labels, calibrated))
    info = {"raw_brier": before, "cross_fitted_sigmoid_brier": after, "used_sigmoid": after < before}
    if not info["used_sigmoid"]:
        return scores.ml, None, info
    model.fit(log_odds, scores.labels)
    return calibrated, {"slope": float(model.coef_[0, 0]), "intercept": float(model.intercept_[0])}, info


def cutoff_metrics(scores: Scores, values: np.ndarray, cutoff: int) -> tuple[float, float, int, int]:
    """Return F1, recall, protected false positives and all false positives."""
    flagged = values >= cutoff
    tp = int(np.sum(flagged & scores.labels))
    fp = int(np.sum(flagged & ~scores.labels))
    positives = int(scores.labels.sum())
    return 2 * tp / (positives + tp + fp), tp / positives, int(np.sum(flagged & scores.protected)), fp


def choose_cutoff(scores: Scores, values: np.ndarray, minimum: int = 1) -> tuple[int, float, int]:
    """Maximize F1 and break ties toward fewer genuine bank and delivery alerts."""
    best = None
    for cutoff in range(minimum, 101):
        f1, _, protected_fp, fp = cutoff_metrics(scores, values, cutoff)
        candidate = (f1, -protected_fp, -fp, cutoff)
        if best is None or candidate > best:
            best = candidate
    f1, protected_penalty, _, cutoff = best
    return cutoff, f1, -protected_penalty


def tune(settings: dict, scores: Scores, ml: np.ndarray) -> tuple[dict, pd.DataFrame, dict, np.ndarray]:
    """Select the fusion weight, high cutoff and warning cutoff on validation."""
    sweep = []
    for step in range(21):
        weight = step / 20
        blended = np.where(scores.has_evidence, np.rint(weight * (ml * 100) + (1 - weight) * scores.rules), 0)
        cutoff, f1, protected_fp = choose_cutoff(scores, blended, minimum=2)
        sweep.append({"ml_weight": weight, "high_threshold": cutoff, "f1": f1, "protected_fp": protected_fp})
    best = max(sweep, key=lambda row: (row["f1"], -row["protected_fp"], -abs(row["ml_weight"] - 0.5)))
    weight = best["ml_weight"]
    high = best["high_threshold"]
    blended = np.where(scores.has_evidence, np.rint(weight * (ml * 100) + (1 - weight) * scores.rules), 0)
    floor_engine = RiskEngine(**settings)
    floor_mask = np.array([bool(floor_engine.matching_floor(result)) for result in scores.rule_matches])
    lower_options = []
    for cutoff in range(1, high):
        effective = np.where(floor_mask, np.maximum(blended, cutoff), blended)
        _, recall, protected_fp, fp = cutoff_metrics(scores, effective, cutoff)
        lower_options.append((recall, protected_fp, fp, cutoff))
    recall, _, _, low = max(
        lower_options,
        key=lambda item: (item[0] >= RECALL_TARGET, min(item[0], RECALL_TARGET), -item[1], -item[2], item[3]),
    )
    config = dict(settings, ml_weight=weight, rules_weight=1 - weight, low_threshold=low, high_threshold=high)
    cutoffs = {"ML only": choose_cutoff(scores, ml * 100)[0], "Rules only": choose_cutoff(scores, scores.rules)[0], "Hybrid": high}
    validation = {"warning_recall": recall, "warning_recall_target": RECALL_TARGET, "cutoffs": cutoffs}
    return config, pd.DataFrame(sweep), validation, np.where(floor_mask, np.maximum(blended, low), blended)


def compare_holdout(predictor: ScamShieldPredictor, rows: pd.DataFrame, scores: Scores,
                    engine: RiskEngine, cutoffs: dict, split: str) -> tuple[list[dict], list[dict]]:
    """Measure a holdout and retain evidence for each wrong binary prediction."""
    reports = [engine.calculate_risk(prob, rules) for prob, rules in zip(scores.ml, scores.rule_matches)]
    variants = {
        "ML only": [engine.calibrate(prob) * 100 for prob in scores.ml],
        "Rules only": scores.rules.tolist(),
        "Hybrid": [report["risk_score"] if available else 0
                   for report, available in zip(reports, scores.has_evidence)],
    }
    metrics = [
        {"split": split, "system": name, **summarize(scores.labels, values, cutoffs[name]),
         "insufficient_information": int((~scores.has_evidence).sum()) if name == "Hybrid" else 0}
        for name, values in variants.items()
    ]
    errors = []
    for index, (text, label) in enumerate(zip(rows["text"], scores.labels)):
        wrong = [name for name, values in variants.items() if (values[index] >= cutoffs[name]) != label]
        if not wrong:
            continue
        reviewed = redact_feedback(text)
        if reviewed.lstrip().startswith(("=", "+", "-", "@")):
            reviewed = "'" + reviewed
        terms = " | ".join(redact_feedback(term.term) for term in predictor.explain(text))
        matches = " | ".join(
            f"{match.category}: {redact_feedback(match.phrase)}"
            for match in scores.rule_matches[index]["summary"]["matches"]
        )
        for name in wrong:
            errors.append({
                "split": split, "system": name, "error": "false negative" if label else "false positive",
                "message": reviewed, "score": variants[name][index],
                "hybrid_band": reports[index]["verdict"] if scores.has_evidence[index] else "Insufficient information",
                "ml_terms": terms, "rule_matches": matches,
            })
    return metrics, errors


def write_plots(directory: Path, sweep: pd.DataFrame, scores: Scores, ml: np.ndarray,
                blended: np.ndarray, config: dict, results: pd.DataFrame) -> None:
    """Save validation diagnostics and final confusion-matrix figures."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(layout="constrained")
    ax.plot(sweep["ml_weight"], sweep["f1"], marker=".")
    ax.axvline(config["ml_weight"], color="tab:orange", linestyle="--")
    ax.set(xlabel="ML weight", ylabel="Validation scam F1")
    fig.savefig(directory / "weight_sweep.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(layout="constrained")
    ax.hist([blended[~scores.labels], blended[scores.labels]], bins=np.arange(0, 105, 5), label=["Legitimate", "Scam"])
    for key, label in (("low_threshold", "Suspicious cutoff"), ("high_threshold", "Potential Scam cutoff")):
        ax.axvline(config[key], linestyle="--", label=label)
    ax.set(xlabel="Validation risk score", ylabel="Messages")
    ax.legend()
    fig.savefig(directory / "score_histograms.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(layout="constrained")
    ax.plot([0, 1], [0, 1], linestyle=":", color="gray")
    curves = [("Raw", scores.ml)]
    if config["calibration"] is not None:
        curves.append(("Cross-fitted sigmoid", ml))
    for name, probabilities in curves:
        fraction, mean = calibration_curve(scores.labels, probabilities, n_bins=8)
        ax.plot(mean, fraction, marker="o", label=name)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed scam fraction", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.savefig(directory / "calibration.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
    for ax, row in zip(axes.flat, results.itertuples()):
        matrix = [[row.tn, row.fp], [row.fn, row.tp]]
        ax.imshow(matrix, cmap="Blues", alpha=0.65)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, matrix[i][j], ha="center", va="center")
        ax.set(title=f"{row.split}: {row.system}", xlabel="Predicted", ylabel="Actual",
               xticks=[0, 1], yticks=[0, 1], xticklabels=["Legit", "Scam"], yticklabels=["Legit", "Scam"])
    fig.savefig(directory / "confusion_matrices.png", dpi=160)
    plt.close(fig)


def audit_external_challenge(
    training: pd.DataFrame, challenge: pd.DataFrame, predictor: ScamShieldPredictor,
    engine: RiskEngine,
) -> dict:
    """Compare the original shipped app and audit similarity on the external benchmark."""
    old = ScamShieldPredictor(legacy_rules=True)
    labels = challenge["label"].eq("scam").to_numpy()
    before = [old.analyze(text)["risk_report"]["risk_score"] for text in challenge["text"]]
    scored = score_rows(predictor, challenge)
    after = [
        engine.calculate_risk(probability, matches)["risk_score"] if available else 0
        for probability, matches, available in zip(scored.ml, scored.rule_matches, scored.has_evidence)
    ]

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    train_features = vectorizer.fit_transform(training["key"])
    challenge_features = vectorizer.transform(challenge["key"])
    closest = (challenge_features @ train_features.T).max(axis=1).toarray().ravel()
    retained = closest < 0.85
    return {
        "original_app": summarize(labels, before, old.risk_engine.high_threshold),
        "near_match_cosine_cutoff": 0.85,
        "near_match_count": int((~retained).sum()),
        "hybrid_without_near_matches": summarize(
            labels[retained], np.array(after)[retained].tolist(), engine.high_threshold
        ),
    }



def run(public_path: Path, local_path: Path, *, model_dir: Path = MODEL_DIR,
        challenge_path: Path = CHALLENGE_PATH, config_path: Path = TUNED_CONFIG,
        report_dir: Path = REPORT_DIR, external_challenge: bool = False) -> dict:
    """Tune on validation, save the settings, then evaluate the two held-out sets."""
    metadata_path = model_dir / "metadata.json"
    model_path = model_dir / "ml_pipeline.joblib"
    if not all(path.is_file() for path in (metadata_path, model_path, challenge_path)):
        raise ValueError("Run Phase 2 with the project datasets to produce a candidate and frozen challenge set first.")
    if (report_dir / "metrics.json").exists():
        raise ValueError("Final holdout metrics already exist in this report directory.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("model_sha256") != hashlib.sha256(model_path.read_bytes()).hexdigest():
        raise ValueError("The candidate does not match the Phase 2 model metadata.")
    if metadata.get("external_challenge", False) != external_challenge:
        raise ValueError("Use the same challenge split policy as Phase 2.")
    splits, hashes = prepare_scam_data(public_path, local_path, challenge_path, external_challenge=external_challenge)
    if hashes != metadata["dataset_sha256"]:
        raise ValueError("The inputs differ from the datasets recorded by Phase 2.")
    settings = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    predictor = ScamShieldPredictor(pipeline_path=model_path, risk_config=TEMPLATE)
    validation = score_rows(predictor, splits["val"])
    ml, calibration, calibration_info = fit_calibration(validation)
    settings["calibration"] = calibration
    config, sweep, policy, blended = tune(settings, validation, ml)

    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    engine = RiskEngine.from_config(config_path)
    results, errors = [], []
    for split in ("test", "challenge"):
        rows = splits[split]
        metrics, mistakes = compare_holdout(predictor, rows, score_rows(predictor, rows), engine, policy["cutoffs"], split)
        results.extend(metrics)
        errors.extend(mistakes)
    comparison = pd.DataFrame(results)
    report_dir.mkdir(parents=True, exist_ok=True)
    write_plots(report_dir, sweep, validation, ml, blended, config, comparison)
    comparison.to_csv(report_dir / "ablation_table.csv", index=False)
    sweep.to_csv(report_dir / "weight_sweep.csv", index=False)
    pd.DataFrame(errors, columns=[
        "split", "system", "error", "message", "score", "hybrid_band", "ml_terms", "rule_matches"
    ]).to_csv(report_dir / "errors.csv", index=False)
    challenge_f1 = comparison[comparison["split"] == "challenge"].set_index("system")["f1"]
    hybrid_wins = bool(challenge_f1["Hybrid"] > max(challenge_f1["ML only"], challenge_f1["Rules only"]))
    report = {
        "dataset_sha256": hashes, "config": config, "validation_policy": policy,
        "model_sha256": metadata["model_sha256"],
        "external_challenge": external_challenge,
        "rules_sha256": hashlib.sha256(RULES_PATH.read_bytes()).hexdigest(),
        "insufficient_information_policy": "Counted as no positive prediction for hybrid metrics.",
        "calibration": calibration_info, "hybrid_beats_both_on_challenge_f1": hybrid_wins,
        "holdout_metrics": comparison.to_dict(orient="records"),
    }
    if external_challenge:
        report["external_challenge_audit"] = audit_external_challenge(
            splits["train"], splits["challenge"], predictor, engine
        )
    (report_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune ScamShield risk scoring on validation data.")
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--external-challenge", action="store_true")
    args = parser.parse_args()
    try:
        result = run(args.public, args.local, external_challenge=args.external_challenge)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print("Hybrid beats both branches on challenge F1:", result["hybrid_beats_both_on_challenge_f1"])
