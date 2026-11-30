import json
import math
from pathlib import Path


class RiskEngine:
    """
    Risk Engine for ScamShield.
    Blends the statistical ML probability with rule-based heuristics 
    to output a final 0-100 risk score and explainable classification.
    """
    def __init__(self, ml_weight=0.4, rules_weight=0.6, rules_cap=60, 
                 low_threshold=35, high_threshold=65, escalation_floors=(), calibration=None):
        """
        Parameters:
        - ml_weight (float): Weight given to ML model probability (0.0 to 1.0)
        - rules_weight (float): Weight given to rule-based indicators (0.0 to 1.0)
        - rules_cap (int): Raw rule score at which the rules contribution is maximized (capped at 100%)
        - low_threshold (int): Upper bound for 'Legitimate / Low Risk' (e.g. 34)
        - high_threshold (int): Lower bound for 'Potential Scam / High Risk' (e.g. 65)
        """
        self.ml_weight = ml_weight
        self.rules_weight = rules_weight
        self.rules_cap = rules_cap
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.escalation_floors = escalation_floors
        self.calibration = calibration
        
        # Ensure weights sum to 1.0
        total_w = self.ml_weight + self.rules_weight
        if total_w != 1.0 and total_w > 0:
            self.ml_weight /= total_w
            self.rules_weight /= total_w

    @classmethod
    def from_config(cls, path: str | Path) -> "RiskEngine":
        """Load scoring settings from a JSON-compatible YAML file."""
        settings = json.loads(Path(path).read_text(encoding="utf-8"))
        low, high = settings["low_threshold"], settings["high_threshold"]
        if type(low) is not int or type(high) is not int or not 0 < low < high <= 100:
            raise ValueError("Risk thresholds must be ordered integer scores from 1 to 100.")
        if min(settings["ml_weight"], settings["rules_weight"]) < 0 or not math.isclose(
            settings["ml_weight"] + settings["rules_weight"], 1.0
        ):
            raise ValueError("Risk weights must be nonnegative and add to 1.")
        if settings["rules_cap"] <= 0:
            raise ValueError("The rule cap must be positive.")
        return cls(**settings)

    def calibrate(self, probability: float) -> float:
        """Apply the fitted sigmoid when calibration was selected on validation."""
        if self.calibration is None:
            return probability
        probability = min(max(probability, 1e-6), 1 - 1e-6)
        log_odds = math.log(probability / (1 - probability))
        estimate = self.calibration["slope"] * log_odds + self.calibration["intercept"]
        return 1 / (1 + math.exp(-max(-700, min(700, estimate))))

    def matching_floor(self, rule_results: dict) -> str | None:
        """Return the first configured combination that qualifies for escalation."""
        for floor in self.escalation_floors:
            matches = all(rule_results.get(key, {}).get("detected") for key in floor["all_of"])
            url_flag = rule_results.get("url_analysis", {}).get("sub_indicators")
            if matches and (not floor.get("require_url_warning") or url_flag):
                return floor["reason"]
        return None

    def calculate_risk(self, ml_probability, rule_results):
        """
        Blends ML confidence and rule scores into a normalized 0-100 score.
        
        Parameters:
        - ml_probability (float): Spam probability from ML classifier (0.0 to 1.0)
        - rule_results (dict): Output dictionary from ScamIndicatorEngine.analyze_message()
        
        Returns:
        - dict: Detailed risk report containing score, verdict, explanation, and calculation audit.
        """
        # Extract raw rules score from summary
        summary = rule_results.get("summary", {})
        raw_rules_score = summary.get("aggregate_rule_score", 0)
        
        # 1. Normalize the rules score (capping it at the designated rules_cap)
        if "normalized_rule_score" in summary:
            rules_normalized = float(summary["normalized_rule_score"])
            rule_audit = f"Capped at 100 = {rules_normalized:.1f}%"
        else:
            rules_normalized = min(100.0, (raw_rules_score / self.rules_cap) * 100.0)
            rule_audit = f"Normalized (capped at {self.rules_cap}) = {rules_normalized:.1f}%"
        
        # Convert ML probability to percentage
        ml_probability = self.calibrate(ml_probability)
        ml_percentage = ml_probability * 100.0
        
        # 2. Compute blended score
        blended_score = (self.ml_weight * ml_percentage) + (self.rules_weight * rules_normalized)
        final_score = int(round(blended_score))
        
        # Ensure final score resides strictly in [0, 100]
        final_score = max(0, min(100, final_score))
        blended_rounded = final_score
        escalation = self.matching_floor(rule_results)
        if escalation:
            final_score = max(final_score, self.low_threshold)
        
        # 3. Determine Verdict based on configurable thresholds
        if final_score < self.low_threshold:
            verdict = "Legitimate"
            severity = "Low Risk"
            verdict_symbol = "🟢"
        elif final_score < self.high_threshold:
            verdict = "Suspicious"
            severity = "Medium Risk"
            verdict_symbol = "🟡"
        else:
            verdict = "Potential Scam"
            severity = "High Risk"
            verdict_symbol = "🔴"
            
        # 4. Check for Model vs Rules Disagreements
        # High ML confidence of spam, but no rules triggered (e.g. general commercial spam)
        disagreement = False
        disagreement_type = None
        disagreement_explanation = ""
        
        if ml_percentage >= 75.0 and raw_rules_score <= 22:
            disagreement = True
            disagreement_type = "High ML / Low Rules"
            disagreement_explanation = (
                "The statistical ML model flagged this message as spam-like based on word frequency patterns, "
                "but the rule engine did not detect any explicit scam markers (such as urgency or link bait). "
                "This message is highly likely to be generic promotional advertising or marketing spam."
            )
        # Low ML confidence of spam, but multiple high-severity rules triggered (e.g. targeted scam with novel wording)
        elif ml_percentage <= 30.0 and raw_rules_score >= 25:
            disagreement = True
            disagreement_type = "Low ML / High Rules"
            disagreement_explanation = (
                "The rule engine detected critical scam indicators (like credential requests, urgency, or links), "
                "but the ML model did not flag it as spam-like. This occurs when a scam uses conversational or "
                "unconventional phrasing that the ML model has not encountered in its static training dataset. "
                "You should treat this message with heightened caution."
            )
            
        # 5. Compile explanation rationale
        if disagreement:
            general_explanation = disagreement_explanation
        else:
            if verdict == "Legitimate":
                general_explanation = "This message displays characteristics consistent with safe, normal communication."
            elif verdict == "Suspicious":
                general_explanation = (
                    "This message contains some suspicious patterns (e.g., numbers, links, or minor urgencies) "
                    "but lacks conclusive evidence of a highly malicious scam. Verify the sender."
                )
            else:
                general_explanation = (
                    "This message matches strong statistical patterns of spam and exhibits multiple "
                    "dangerous scam indicators (such as credential harvesting, threats, or financial bait)."
                )
                
        # 6. Audit logs showing the math
        calculation_steps = [
            {"step": "ML Spam Probability", "value": f"{ml_percentage:.1f}%", "contribution": f"Weighted {self.ml_weight*100:.0f}% = {self.ml_weight*ml_percentage:.1f} points"},
            {"step": "Raw Rule Score", "value": f"{raw_rules_score} pts", "contribution": rule_audit},
            {"step": "Rule Contribution", "value": f"{rules_normalized:.1f}%", "contribution": f"Weighted {self.rules_weight*100:.0f}% = {self.rules_weight*rules_normalized:.1f} points"},
            {"step": "Final Blended Calculation", "value": f"{self.ml_weight*ml_percentage:.1f} + {self.rules_weight*rules_normalized:.1f} = {blended_score:.1f}", "contribution": f"Rounded to {blended_rounded}/100"}
        ]
        if final_score > blended_rounded:
            calculation_steps.append({
                "step": "Escalation to Suspicious",
                "value": escalation,
                "contribution": f"Raised to {final_score}/100",
            })
            general_explanation = escalation
        
        return {
            "risk_score": final_score,
            "verdict": verdict,
            "severity": severity,
            "symbol": verdict_symbol,
            "ml_probability": ml_probability,
            "ml_percentage": ml_percentage,
            "raw_rules_score": raw_rules_score,
            "rules_normalized": rules_normalized,
            "disagreement": disagreement,
            "disagreement_type": disagreement_type,
            "explanation": general_explanation,
            "calculation_steps": calculation_steps
        }
