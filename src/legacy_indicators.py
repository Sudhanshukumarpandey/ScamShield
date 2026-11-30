import re

class ScamIndicatorEngine:
    """
    Rule-based engine to scan messages for patterns and keywords associated with scams.
    Returns structured results containing match lists, severity scores, and explanations.
    """
    def __init__(self):
        # Define keyword lists / patterns for different risk dimensions
        self.rules = {
            "urgency": {
                "pattern": re.compile(
                    r"\b(urgently?|immediately?|act now|within \d+ (hours?|mins?|days?)|last chance|expir(es?|y|ed?) today|asap|quick(ly)?|fast|now|attention|hurry|final warning)\b", 
                    re.IGNORECASE
                ),
                "name": "Urgency / Pressure",
                "default_score": 12,
                "explanation": "Creates a false sense of urgency, forcing the recipient to act quickly before thinking."
            },
            "financial_bait": {
                "pattern": re.compile(
                    r"\b(won|win|winner|lotteri?es?|cashback|rewards?|free cash|priz(es?|d)|lotteri?|bonus(es?)?|investment|cash|claim|wealth|earn|gift|refund)\b|[\$\£\€\₹]", 
                    re.IGNORECASE
                ),
                "name": "Financial Bait / Reward",
                "default_score": 15,
                "explanation": "Promises financial gains, prizes, or free money to lure the recipient into cooperating."
            },
            "payment_request": {
                "pattern": re.compile(
                    r"\b(send money|transfer|payment required|pay now|processing fee|deposit|wire transfer|payment url|upi id|remit|pay me|gift card|crypto transfer)\b", 
                    re.IGNORECASE
                ),
                "name": "Payment Request",
                "default_score": 15,
                "explanation": "Requests an upfront payment, fee, or money transfer under some pretext."
            },
            "credential_request": {
                "pattern": re.compile(
                    r"\b(passwords?|otps?|pins?|cvvs?|bank details|account verification|login details|security questions?|card details|credentials?|verify credentials?|confirm identity)\b", 
                    re.IGNORECASE
                ),
                "name": "Credential / Identity Request",
                "default_score": 20,
                "explanation": "Asks for highly sensitive personal keys, PINs, OTPs, or passwords to gain access to accounts."
            },
            "threat_language": {
                "pattern": re.compile(
                    r"\b((account|card|access|subscription) (will be|is|has been) (block(ed)?|suspend(ed)?|terminat(ed)?|deactivat(ed)?|restricted)|legal action|penalti(es?)?|fine|arrest|prosecut(ion|ed)?|court summons?|police case)\b", 
                    re.IGNORECASE
                ),
                "name": "Threats / Coercion",
                "default_score": 15,
                "explanation": "Uses threats of legal action, penalty, or service suspension to scare the recipient into compliance."
            },
            "impersonation": {
                "pattern": re.compile(
                    r"\b(sbi|hdfc|icici|chase|paypal|venmo|bank|police|customs?|tax department|income tax|irs|hmrc|dhl|fedex|ups|post office|amazon|netflix|support desk|customer service|official support|bank manager|security center)\b", 
                    re.IGNORECASE
                ),
                "name": "Brand / Authority Impersonation",
                "default_score": 10,
                "explanation": "Impersonates authorities (police, tax departments) or reputable brands (DHL, Amazon, Netflix) to establish trust."
            }
        }
        
        # URL detection and shorteners
        self.url_regex = re.compile(r'https?://\S+|www\.\S+|\b\S+\.(?:com|net|org|xyz|info|click|top|online|fit|cc|co|me|biz|in|us|uk|de|xyz)/\S*', re.IGNORECASE)
        self.shortener_regex = re.compile(r'\b(?:bit\.ly|tinyurl\.com|t\.co|is\.gd|buff\.ly|adf\.ly|ow\.ly|rebrand\.ly|tiny\.cc)\b', re.IGNORECASE)
        self.ip_regex = re.compile(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b')
        self.suspicious_tld_regex = re.compile(r'\.(xyz|info|click|top|online|fit|cc|work|gdn|party|science|study|support)\b', re.IGNORECASE)

    def analyze_urls(self, text):
        """
        Extracts URLs and performs structural analysis to evaluate risk.
        """
        urls = self.url_regex.findall(text)
        
        url_analysis = {
            "name": "Suspicious URL Structure",
            "detected": False,
            "matched_terms": [],
            "score": 0,
            "sub_indicators": [],
            "explanation": "Flagged due to unusual technical properties or insecure links."
        }
        
        if not urls:
            return url_analysis
            
        url_analysis["detected"] = True
        url_analysis["matched_terms"] = urls
        
        base_score = 10  # Base penalty for containing any URL in SMS contexts
        sub_indicators = []
        
        for url in urls:
            # Check for lack of HTTPS
            if url.lower().startswith("http://"):
                base_score += 5
                sub_indicators.append("Lack of HTTPS (Insecure link)")
                
            # Check for URL Shortener
            if self.shortener_regex.search(url):
                base_score += 5
                sub_indicators.append("URL Shortener used (Hides final destination)")
                
            # Check for IP address instead of domain
            if self.ip_regex.search(url):
                base_score += 10
                sub_indicators.append("IP Address instead of Domain (Highly unusual)")
                
            # Check for suspicious TLD
            if self.suspicious_tld_regex.search(url):
                base_score += 5
                sub_indicators.append("Suspicious Domain Extension (.xyz, .info, .click, etc.)")
                
            # Check for extreme length
            if len(url) > 60:
                base_score += 3
                sub_indicators.append("Suspiciously long or obfuscated link")
                
            # Check for hyphen/dot stuffing
            if url.count('-') > 3 or url.count('.') > 3:
                base_score += 3
                sub_indicators.append("Link contains excessive dots/hyphens (Typo-squatting signal)")
                
        # Caps the URL indicator score at 25 max
        url_analysis["score"] = min(base_score, 25)
        url_analysis["sub_indicators"] = list(set(sub_indicators))
        
        if sub_indicators:
            url_analysis["explanation"] = f"URLs found with warning signals: {', '.join(url_analysis['sub_indicators'])}."
        else:
            url_analysis["explanation"] = "Message contains a link, which requires caution."
            
        return url_analysis

    def analyze_message(self, text):
        """
        Analyzes a message against all standard rules and URL checks.
        
        Parameters:
        - text (str): The raw user message.
        
        Returns:
        - dict: A dictionary mapping indicator IDs to their structured results,
                along with an aggregate summary.
        """
        results = {}
        total_rule_score = 0
        indicators_matched = []
        
        # 1. Evaluate keyword rule groups
        for key, rule in self.rules.items():
            matches = rule["pattern"].findall(text)
            
            # De-duplicate matches
            matched_terms = list(set([m[0] if isinstance(m, tuple) else m for m in matches if m]))
            # Clean empty strings from matched list
            matched_terms = [m for m in matched_terms if m.strip()]
            
            detected = len(matched_terms) > 0
            score = rule["default_score"] if detected else 0
            
            results[key] = {
                "name": rule["name"],
                "detected": detected,
                "matched_terms": matched_terms,
                "score": score,
                "explanation": rule["explanation"]
            }
            
            if detected:
                total_rule_score += score
                indicators_matched.append(rule["name"])
                
        # 2. Evaluate URLs
        url_results = self.analyze_urls(text)
        results["url_analysis"] = url_results
        
        if url_results["detected"]:
            total_rule_score += url_results["score"]
            indicators_matched.append(url_results["name"])
            
        # 3. Add summary elements
        results["summary"] = {
            "total_indicators_matched": len(indicators_matched),
            "indicators_list": indicators_matched,
            "aggregate_rule_score": total_rule_score
        }
        
        return results
