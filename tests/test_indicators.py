from unittest import TestCase

from src.indicators import ScamIndicatorEngine
from src.predictor import ScamShieldPredictor


class HardenedIndicatorTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ScamIndicatorEngine()
        cls.predictor = ScamShieldPredictor()

    def test_obfuscated_phrases_match_the_original_text(self):
        cases = [
            ("S3nd your OTP", "credential_request"),
            ("Please enter your p!n", "credential_request"),
            ("Share your passsword", "credential_request"),
            ("Send me your o t p", "credential_request"),
            ("Ｔｒａｎｓｆｅｒ money", "payment_request"),
            ("P@Y now", "payment_request"),
            ("Claim your pr!ze", "financial_bait"),
            ("Act noooow", "urgency"),
            ("Enter your p.i.n", "credential_request"),
            ("Please ver!fy your KYC", "credential_request"),
        ]
        for message, category in cases:
            with self.subTest(message=message):
                matches = [match for match in self.engine.scan(message).matches if match.category == category]
                self.assertTrue(matches)
                for match in matches:
                    self.assertEqual(message[slice(*match.span)], match.phrase)

    def test_context_and_category_caps(self):
        self.assertEqual(self.engine.scan("The train was fine. I can transfer the files now.").score, 0)
        self.assertEqual(self.engine.scan("Never share your OTP with customer service.").score, 0)
        mixed = self.engine.scan("Never share your OTP. Now send me your OTP.")
        self.assertEqual([match.phrase for match in mixed.matches], ["send me your OTP"])
        many = self.engine.scan("Send money. " * 20)
        self.assertEqual(many.details["payment_request"]["score"], 32)
        self.assertEqual(sum(match.weight for match in many.matches), 32)

    def test_link_checks_and_combination_bonus(self):
        clean = self.engine.scan("Details at https://www.hdfcbank.com/help?topic=otp")
        self.assertFalse(clean.details["url_analysis"]["detected"])
        result = self.engine.scan("Enter your UPI PIN at https://sbi.co.in@xn--demo.xyz/verify")
        self.assertTrue(result.details["url_analysis"]["detected"])
        self.assertEqual(len(result.details["url_analysis"]["sub_indicators"]), 3)
        self.assertIn("credential_link", [combo["id"] for combo in result.combos])
        refund = self.engine.scan("Scan the QR code and enter your UPI PIN to receive your refund.")
        self.assertIn("credential_reward", [combo["id"] for combo in refund.combos])

    def test_every_configured_term_category_has_an_enforced_cap(self):
        examples = {
            "urgency": "Act now.",
            "payment_request": "Send money.",
            "credential_request": "Enter your OTP.",
            "threat_language": "Legal action.",
            "impersonation": "Bank officer.",
            "financial_bait": "Claim your prize.",
            "job_loan_offer": "Guaranteed job.",
            "contact_pressure": "Call this number.",
        }
        self.assertEqual(set(examples), set(self.engine.rules))
        for category, example in examples.items():
            with self.subTest(category=category):
                result = self.engine.scan((example + " ") * 20)
                self.assertEqual(result.details[category]["score"], self.engine.rules[category]["cap"])

    def test_prediction_exposes_model_terms_matches_and_input_limit(self):
        message = "You have won a prize. Claim your reward immediately."
        result = self.predictor.predict(message)
        self.assertTrue(result.ml_terms and result.rule_matches and result.reasons)
        self.assertTrue(all(term.contribution > 0 for term in result.ml_terms))
        self.assertEqual(self.predictor.predict("!!!").verdict, "Insufficient information")
        self.assertIsNone(self.predictor.predict("   ").score)
        self.assertTrue(self.predictor.predict(message + " " * 2000).truncated)
