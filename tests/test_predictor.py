from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import joblib

from src.predictor import Prediction, ScamShieldPredictor
from src.train import make_logistic_regression
from src.train_scam import make_pipeline


class PredictorTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = ScamShieldPredictor()

    def test_blank_input_has_an_explanation(self):
        result = self.predictor.predict("    ")
        self.assertEqual(result.verdict, "Insufficient information")
        self.assertIsNone(result.score)
        self.assertIn("Enter a message", result.reasons[0])

    def test_out_of_vocabulary_has_no_risk_score(self):
        result = self.predictor.predict("!!!")
        self.assertIsNone(result.score)
        self.assertEqual(result.ml_terms, ())

    def test_exact_input_limit_preserves_text(self):
        report = self.predictor.analyze("a" * 2000)
        self.assertEqual(len(report["message"]), 2000)
        self.assertFalse(report["truncated"])

    def test_long_input_is_truncated_with_a_flag(self):
        report = self.predictor.analyze("Some news. " + "a" * 2000 + " send your OTP.")
        self.assertEqual(len(report["message"]), 2000)
        self.assertTrue(report["truncated"])
        self.assertFalse(report["rule_results"]["credential_request"]["detected"])

    def test_structured_result_fields(self):
        self.assertEqual(
            {field.name for field in fields(Prediction)},
            {"verdict", "score", "ml_prob", "rule_score", "ml_terms", "rule_matches", "reasons",
             "model_version", "truncated"},
        )

    def test_explanation_terms_are_ranked(self):
        terms = self.predictor.explain("You have won a free prize. Claim your reward.", k=3)
        self.assertTrue(terms)
        self.assertLessEqual(len(terms), 3)
        contributions = [term.contribution for term in terms]
        self.assertEqual(contributions, sorted(contributions, reverse=True))
        self.assertGreater(min(contributions), 0)

    def test_candidate_explains_word_and_character_features(self):
        texts = ["claim your prize " + time for time in ("today", "tomorrow", "now")]
        texts += ["class meets " + time for time in ("today", "tomorrow", "Monday")]
        model = make_pipeline(make_logistic_regression()).fit(texts, [1, 1, 1, 0, 0, 0])
        with TemporaryDirectory() as directory:
            artifact = Path(directory) / "pipeline.joblib"
            joblib.dump(model, artifact)
            predictor = ScamShieldPredictor(pipeline_path=artifact)
            terms = predictor.explain("claim your prize", k=100)
        self.assertEqual({term.feature_type for term in terms}, {"word", "character"})
