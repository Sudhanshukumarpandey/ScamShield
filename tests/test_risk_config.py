from unittest import TestCase

from src.risk_engine import RiskEngine
from src.tune_risk import TEMPLATE


class RiskConfigTests(TestCase):
    def test_rounding_precedes_band_comparison(self):
        engine = RiskEngine(ml_weight=1, rules_weight=0)
        for score, band in [(34, "Legitimate"), (35, "Suspicious"),
                            (64, "Suspicious"), (65, "Potential Scam")]:
            with self.subTest(score=score):
                report = engine.calculate_risk(score / 100, {})
                self.assertEqual(report["verdict"], band)
        self.assertEqual(engine.calculate_risk(0.349, {})["verdict"], "Suspicious")

    def test_floor_requires_both_indicators_and_a_link_warning(self):
        engine = RiskEngine.from_config(TEMPLATE)
        rules = {
            "credential_request": {"detected": True},
            "url_analysis": {"detected": True, "sub_indicators": []},
        }
        self.assertEqual(engine.calculate_risk(0.0, rules)["verdict"], "Legitimate")
        rules["url_analysis"]["sub_indicators"].append("Link warning")
        report = engine.calculate_risk(0.0, rules)
        self.assertEqual(report["verdict"], "Suspicious")
        self.assertEqual(report["risk_score"], engine.low_threshold)
        self.assertEqual(report["calculation_steps"][-1]["step"], "Escalation to Suspicious")
