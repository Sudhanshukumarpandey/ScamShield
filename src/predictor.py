import os
import sys
from dataclasses import dataclass
from pathlib import Path
import joblib

# Make sure project directory is in system path for imports
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if base_dir not in sys.path:
    sys.path.append(base_dir)

from src.preprocessing import TextPreprocessor
from src.indicators import RuleMatch, ScamIndicatorEngine
from src.legacy_indicators import ScamIndicatorEngine as LegacyIndicatorEngine
from src.risk_engine import RiskEngine


@dataclass(frozen=True)
class MLTerm:
    term: str
    contribution: float
    feature_type: str


@dataclass(frozen=True)
class Prediction:
    verdict: str
    score: int | None
    ml_prob: float | None
    rule_score: int
    ml_terms: tuple[MLTerm, ...]
    rule_matches: tuple[RuleMatch, ...]
    reasons: tuple[str, ...]
    model_version: str
    truncated: bool = False


class ScamShieldPredictor:
    """
    Coordinator class that integrates the NLP Preprocessing Pipeline,
    Machine Learning Classifier, and Scam Heuristics Engine.
    Exposes a clean API for prediction and explainable verification.
    """
    def __init__(self, model_dir=None, *, pipeline_path=None, risk_config=None, legacy_rules=False):
        if model_dir is None:
            model_dir = os.path.join(base_dir, "models")
            
        model_path = os.path.join(model_dir, "scam_model.pkl")
        vectorizer_path = os.path.join(model_dir, "tfidf_vectorizer.pkl")
        
        # Validate existence of model files
        self.pipeline = joblib.load(pipeline_path) if pipeline_path is not None else None
        if self.pipeline is None and (not os.path.exists(model_path) or not os.path.exists(vectorizer_path)):
            raise FileNotFoundError(
                f"Missing required model files in {model_dir}. Please run 'python src/train.py' first."
            )
            
        # Load serialized components
        if self.pipeline is None:
            self.model = joblib.load(model_path)
            self.vectorizer = joblib.load(vectorizer_path)
        
        # Initialize internal modules
        self.preprocessor = TextPreprocessor(use_stemming=True)
        self.indicator_engine = LegacyIndicatorEngine() if legacy_rules else ScamIndicatorEngine()
        self.risk_engine = RiskEngine.from_config(risk_config) if risk_config is not None else RiskEngine()
        self.model_version = Path(pipeline_path).name if pipeline_path is not None else "legacy-sms-logistic-regression"
        self.input_limit = 5000 if legacy_rules else 2000
        self.legacy_rules = legacy_rules

    def explain(self, text: str, k: int = 5) -> tuple[MLTerm, ...]:
        """Rank the active positive feature contributions to the model's log-odds."""
        if not text or k <= 0:
            return ()
        text = self._limit_text(text)
        if self.pipeline is None:
            features = self.vectorizer.transform([self.preprocessor.preprocess(text)]).tocsr()
            names = self.vectorizer.get_feature_names_out()
            coefficients = self.model.coef_[0]
        else:
            union = self.pipeline.named_steps["features"]
            features = union.transform([text]).tocsr()
            names = union.get_feature_names_out()
            coefficients = self.pipeline.named_steps["classifier"].coef_[0]
        terms = []
        for index, value in zip(features.indices, features.data):
            contribution = float(coefficients[index] * value)
            if contribution > 0:
                name = str(names[index])
                feature_type, term = name.split("__", 1) if self.pipeline is not None else ("word", name)
                terms.append(MLTerm(term, contribution, feature_type))
        return tuple(sorted(terms, key=lambda term: (-term.contribution, term.term))[:k])

    def _limit_text(self, message: str) -> str:
        if len(message) <= self.input_limit:
            return message
        if self.input_limit == 5000:
            return message[:2500] + " ... " + message[-2500:]
        return message[:self.input_limit]

    def predict(self, text: str) -> Prediction:
        """Return a structured verdict and evidence for a message."""
        report = self.analyze(text)
        if not report["message"]:
            return Prediction("Insufficient information", None, None, 0, (), (),
                              ("Enter a message to analyze.",), self.model_version)
        risk = report["risk_report"]
        summary = report["rule_results"]["summary"]
        return Prediction(
            risk["verdict"], risk["risk_score"], risk["ml_probability"], summary["aggregate_rule_score"],
            self.explain(report["message"]), summary.get("matches", ()),
            (risk["explanation"], *(combo["reason"] for combo in summary.get("combinations", ()))),
            self.model_version, truncated=report["truncated"],
        )

    def analyze(self, message):
        """
        Coordinates the analysis pipeline:
        Raw Text -> Preprocessing -> ML Classifying + Rule Matching -> Risk Score Blending.
        
        Parameters:
        - message (str): The raw string message from the user.
        
        Returns:
        - dict: A complete, structured verification report.
        """
        # 1. Edge Case: Handle empty or null inputs
        if not message or not isinstance(message, str) or not message.strip():
            rule_results = self.indicator_engine.analyze_message("")
            risk_report = self.risk_engine.calculate_risk(0.0, rule_results)
            risk_report["explanation"] = "No text provided. Enter a message to analyze."
            return {
                "message": "",
                "preprocessed_message": "",
                "ml_probability": 0.0,
                "truncated": False,
                "rule_results": rule_results,
                "risk_report": risk_report
            }
            
        # 2. Apply the same input limit to scoring and explanations.
        truncated = len(message) > self.input_limit
        message = self._limit_text(message)
            
        # 3. Clean and preprocess message
        if self.pipeline is None:
            preprocessed = self.preprocessor.preprocess(message)
        else:
            word_vectorizer = self.pipeline.named_steps["features"].transformer_list[0][1]
            preprocessed = word_vectorizer.preprocessor(message)
        
        # 4. Extract ML Spam Probability
        # If preprocessing strips everything, default probability to 0.0
        has_features = False
        if not preprocessed.strip():
            ml_prob = 0.0
        elif self.pipeline is not None:
            tfidf_features = self.pipeline.named_steps["features"].transform([message])
            has_features = bool(tfidf_features.nnz)
            ml_prob = float(self.pipeline.named_steps["classifier"].predict_proba(tfidf_features)[0][1])
        else:
            tfidf_features = self.vectorizer.transform([preprocessed])
            has_features = bool(tfidf_features.nnz)
            # Extract probability of the positive class (spam, index 1)
            ml_prob = float(self.model.predict_proba(tfidf_features)[0][1])
            
        # 5. Extract Rule-Based Scam Heuristics
        rule_results = self.indicator_engine.analyze_message(message)
        
        # 6. Compute Blended Risk Verdict
        risk_report = self.risk_engine.calculate_risk(ml_prob, rule_results)
        if not self.legacy_rules and not has_features and not rule_results["summary"]["total_indicators_matched"]:
            risk_report.update(
                verdict="Insufficient information",
                severity="Unknown",
                symbol="⚪",
                risk_score=None,
                explanation="The model found no recognizable features and the rules found no indicators.",
                calculation_steps=[],
            )
        
        return {
            "message": message,
            "preprocessed_message": preprocessed,
            "ml_probability": ml_prob,
            "truncated": truncated,
            "rule_results": rule_results,
            "risk_report": risk_report
        }
