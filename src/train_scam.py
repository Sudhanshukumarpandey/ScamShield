import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from split_data import ROOT, SEED, SPLIT_DIR
from src.preprocessing import ModelCleaner, TextPreprocessor, clean_for_model
from src.scam_data import CHALLENGE_PATH, prepare_scam_data
from src.train import make_logistic_regression, make_vectorizer


MODEL_DIR = ROOT / "models"
METRICS = {"f1": "f1", "pr_auc": "average_precision"}
CLEANERS = [ModelCleaner(stem, stop) for stem in (False, True) for stop in (False, True)]


def make_pipeline(classifier, cleaner: ModelCleaner = ModelCleaner()) -> Pipeline:
    """Combine word and character TF-IDF features with a classifier."""
    word = TfidfVectorizer(
        preprocessor=cleaner, token_pattern=r"<(?:url|phone|money|num)>|[^\W\d_]+",
        ngram_range=(1, 2), min_df=2, sublinear_tf=True,
    )
    character = TfidfVectorizer(
        preprocessor=cleaner, analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True,
    )
    return Pipeline([
        ("features", FeatureUnion([("word", word), ("character", character)])),
        ("classifier", classifier),
    ])


def compare_models(training: pd.DataFrame) -> tuple[Pipeline, dict]:
    """Tune and compare the three classifiers using only the training pool."""
    texts = training["text"]
    labels = training["label"].eq("scam").astype(int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    grid = [
        {
            "features__word__preprocessor": [cleaner],
            "features__character__preprocessor": [cleaner],
            "features__word__ngram_range": [(1, 1), (1, 2)],
            "features__character__ngram_range": [(3, 4), (3, 5)],
            "classifier__C": [1.0, 10.0],
        }
        for cleaner in CLEANERS
    ]
    search = GridSearchCV(
        make_pipeline(make_logistic_regression()), grid, cv=cv, scoring=METRICS,
        refit="f1", error_score="raise",
    ).fit(texts, labels)
    cleaner = search.best_params_["features__word__preprocessor"]
    candidates = [
        {
            "stemming": params["features__word__preprocessor"].stemming,
            "remove_stopwords": params["features__word__preprocessor"].remove_stopwords,
            "word_ngram_range": params["features__word__ngram_range"],
            "character_ngram_range": params["features__character__ngram_range"],
            "C": params["classifier__C"],
            "f1": float(search.cv_results_["mean_test_f1"][index]),
            "pr_auc": float(search.cv_results_["mean_test_pr_auc"][index]),
        }
        for index, params in enumerate(search.cv_results_["params"])
    ]
    scores = {"logistic_regression": candidates[search.best_index_]}
    for name, classifier in {
        "multinomial_naive_bayes": MultinomialNB(alpha=0.1),
        "linear_svc": LinearSVC(C=1.0, class_weight="balanced", random_state=SEED),
    }.items():
        pipeline = make_pipeline(classifier, cleaner).set_params(
            features__word__ngram_range=search.best_params_["features__word__ngram_range"],
            features__character__ngram_range=search.best_params_["features__character__ngram_range"],
        )
        result = cross_validate(pipeline, texts, labels, cv=cv, scoring=METRICS, error_score="raise")
        scores[name] = {metric: float(result[f"test_{metric}"].mean()) for metric in METRICS}
    return search.best_estimator_, {"models": scores, "logistic_grid": candidates}


def train_scam_pipeline(
    public_path: Path, local_path: Path, challenge_path: Path = CHALLENGE_PATH, model_dir: Path = MODEL_DIR,
    *, external_challenge: bool = False,
) -> dict:
    """Train a separate candidate and compare with Phase 1 on the frozen challenge set."""
    splits, hashes = prepare_scam_data(public_path, local_path, challenge_path, external_challenge=external_challenge)
    candidate, cv_results = compare_models(splits["train"])
    challenge = splits["challenge"]
    labels = challenge["label"].eq("scam").astype(int)

    baseline_training = pd.read_csv(SPLIT_DIR / "train.csv", keep_default_na=False)
    legacy_preprocessor = TextPreprocessor(use_stemming=True)
    # Exclude challenge equivalents from the baseline refit as a safeguard across pools.
    clean_keys = baseline_training["message"].map(clean_for_model)
    legacy_keys = set(challenge["text"].map(legacy_preprocessor.preprocess))
    excluded = clean_keys.isin(challenge["key"]) | baseline_training["processed_message"].isin(legacy_keys)
    baseline_training = baseline_training.loc[~excluded]
    vectorizer = make_vectorizer()
    baseline = make_logistic_regression().fit(
        vectorizer.fit_transform(baseline_training["processed_message"]),
        baseline_training["label_encoded"],
    )
    baseline_predictions = baseline.predict(
        vectorizer.transform(challenge["text"].map(legacy_preprocessor.preprocess))
    )
    baseline_f1 = float(f1_score(labels, baseline_predictions, zero_division=0))
    candidate_f1 = float(f1_score(labels, candidate.predict(challenge["text"]), zero_division=0))
    metadata = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "scikit_learn_version": sklearn.__version__,
        "seed": SEED,
        "dataset_sha256": hashes,
        "external_challenge": external_challenge,
        "split_sizes": {name: len(rows) for name, rows in splits.items()},
        "cross_validation": cv_results,
        "selected_classifier": "logistic_regression",
        "selection_rationale": "Logistic Regression retains probability output and readable feature coefficients.",
        "challenge_f1": {"phase_1": baseline_f1, "phase_2": candidate_f1},
        "baseline_rows_excluded_for_overlap": int(excluded.sum()),
        "challenge_acceptance_passed": candidate_f1 > baseline_f1,
        "test_metrics": None,
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "ml_pipeline.joblib"
    joblib.dump(candidate, model_path)
    metadata["model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the ScamShield Phase 2 model.")
    parser.add_argument("--public", required=True, type=Path, help="Mendeley Dataset_5971 CSV or ZIP")
    parser.add_argument("--local", required=True, type=Path, help="Labeled Indian-context messages")
    parser.add_argument("--external-challenge", action="store_true", help="Reserve all 120 reviewed local rows for evaluation only")
    args = parser.parse_args()
    try:
        result = train_scam_pipeline(args.public, args.local, external_challenge=args.external_challenge)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result["challenge_f1"], indent=2))
    if not result["challenge_acceptance_passed"]:
        parser.exit(2, "The candidate did not improve challenge-set F1.\n")
