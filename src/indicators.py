import html
import ipaddress
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from src.preprocessing import normalize_for_rules


RULES_PATH = Path(__file__).resolve().parents[1] / "config" / "rules.yaml"
_GLYPH = re.compile(r"&(?:#[0-9]+|#x[0-9a-f]+|[a-z][a-z0-9]+);|.", re.I | re.S)
_WORD = re.compile(r"\b(?:[a-z][ ._-]+){2,}[a-z]\b|\b[a-z0-9]+(?:[!@$]+[a-z0-9]+)*\b")
_REPEAT = re.compile(r"([a-z])\1{2,}")
_URL_MESSAGES = {
    "insecure": "Link uses HTTP",
    "shortener": "Link uses a URL shortener",
    "ip": "Link uses an IP address as its host",
    "userinfo": "Link contains user information before the host",
    "punycode": "Link contains a Punycode domain label",
    "tld": "Link uses a domain extension flagged by the rules",
    "complex_host": "Host has many hyphens or labels",
    "brand": "Host mentions a brand outside its configured domains",
    "invalid": "Link host could not be parsed",
}


@dataclass(frozen=True)
class RuleMatch:
    category: str
    phrase: str
    span: tuple[int, int]
    weight: int


@dataclass(frozen=True)
class RuleResult:
    score: int
    matches: tuple[RuleMatch, ...]
    combos: tuple[dict, ...]
    details: dict


def _normalized_glyphs(text: str) -> tuple[str, list[tuple[int, int]]]:
    parts, spans = [], []
    for match in _GLYPH.finditer(text):
        value = unicodedata.normalize("NFKC", html.unescape(match.group())).lower()
        parts.append(value)
        spans.extend([match.span()] * len(value))
    return "".join(parts), spans


def _scan_text(text: str, spans: list[tuple[int, int]], repeat_single: bool) -> tuple[str, list[tuple[int, int]]]:
    parts, offsets = [], []
    start = 0
    for match in _WORD.finditer(text):
        left, right = match.span()
        parts.append(text[start:left])
        offsets.extend(spans[start:left])
        word = match.group()
        if repeat_single:
            word = _REPEAT.sub(r"\1", word)
        word = normalize_for_rules(re.sub(r"[ ._-]", "", word))
        parts.append(word)
        offsets.extend([(spans[left][0], spans[right - 1][1])] * len(word))
        start = right
    parts.append(text[start:])
    offsets.extend(spans[start:])
    return "".join(parts), offsets


class ScamIndicatorEngine:
    """Score contextual scam indicators and retain spans in the original message."""

    def __init__(self, config_path: str | Path = RULES_PATH):
        self.settings = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.rules = self.settings["categories"]
        self.patterns = {
            category: [re.compile(pattern) for pattern in rule["patterns"]]
            for category, rule in self.rules.items()
        }
        self.negative_prefix = re.compile(self.settings["negative_prefix"])
        self.url_settings = self.settings["url"]
        self.url_regex = re.compile(self.url_settings["pattern"])

    def _url_flags(self, url: str) -> list[str]:
        try:
            parsed = urlsplit(url if "://" in url else "//" + url)
            host = (parsed.hostname or "").rstrip(".")
        except ValueError:
            return ["invalid"]
        if not host:
            return ["invalid"]
        labels = host.split(".")
        try:
            ipaddress.ip_address(host)
        except ValueError:
            is_ip = False
        else:
            is_ip = True
        brand_parts = set(re.split(r"[.-]", host))
        brand_impersonation = any(
            (brand in brand_parts or f"-{brand}-" in f"-{host.replace('.', '-')}-")
            and not any(host == domain or host.endswith("." + domain) for domain in domains)
            for brand, domains in self.url_settings["brands"].items()
        )
        checks = {
            "insecure": parsed.scheme == "http",
            "shortener": host in self.url_settings["shorteners"],
            "ip": is_ip,
            "userinfo": "@" in parsed.netloc,
            "punycode": any(label.startswith("xn--") for label in labels),
            "tld": labels[-1] in self.url_settings["risky_tlds"],
            "complex_host": host.count("-") > self.url_settings["max_hyphens"]
            or len(labels) > self.url_settings["max_host_labels"],
            "brand": brand_impersonation,
        }
        return [flag for flag, detected in checks.items() if detected]

    def _urls(self, text: str, normalized: str, offsets: list[tuple[int, int]]) -> tuple[dict, list[RuleMatch], str]:
        matches, flags = [], []
        masked = list(normalized)
        points = 0
        for match in self.url_regex.finditer(normalized):
            url = match.group().rstrip(".,!?;:)]}\"'")
            start, end = match.start(), match.start() + len(url)
            if not url:
                continue
            masked[start:end] = " " * (end - start)
            warnings = self._url_flags(url)
            if not warnings:
                continue
            flags.extend(warnings)
            weight = min(self.url_settings["cap"] - points, sum(self.url_settings["weights"][flag] for flag in warnings))
            points += weight
            span = offsets[start][0], offsets[end - 1][1]
            matches.append(RuleMatch("url_analysis", text[span[0]:span[1]], span, weight))
        detail = {
            "name": "Suspicious URL Structure",
            "detected": bool(matches), "score": points,
            "matched_terms": list(dict.fromkeys(match.phrase for match in matches)),
            "sub_indicators": [_URL_MESSAGES[flag] for flag in dict.fromkeys(flags)],
            "explanation": "The link has one or more structural warning signals.",
        }
        return detail, matches, "".join(masked)

    def analyze_urls(self, text: str) -> dict:
        """Return the link indicators in the legacy display format."""
        return self._urls(text, *_normalized_glyphs(text))[0]

    def scan(self, text: str) -> RuleResult:
        """Return capped indicator scores, original text matches, and combination bonuses."""
        normalized, offsets = _normalized_glyphs(text)
        url_detail, matches, masked = self._urls(text, normalized, offsets)
        variants = [_scan_text(masked, offsets, single) for single in (False, True)]
        details = {}
        for category, rule in self.rules.items():
            spans = set()
            for scan_text, scan_offsets in variants:
                for pattern in self.patterns[category]:
                    for match in pattern.finditer(scan_text):
                        if self.negative_prefix.search(scan_text[max(0, match.start() - 40):match.start()]):
                            continue
                        spans.add((scan_offsets[match.start()][0], scan_offsets[match.end() - 1][1]))
            category_matches = []
            points = 0
            for start, end in sorted(spans):
                weight = min(rule["weight"], rule["cap"] - points)
                category_matches.append(RuleMatch(category, text[start:end], (start, end), weight))
                points += weight
            matches.extend(category_matches)
            details[category] = {
                "name": rule["name"], "explanation": rule["explanation"],
                "detected": bool(category_matches), "score": points,
                "matched_terms": list(dict.fromkeys(match.phrase for match in category_matches)),
            }
        details["url_analysis"] = url_detail
        combos = tuple(combo for combo in self.settings["combinations"] if all(
            details[category]["detected"] for category in combo["all_of"]
        ))
        score = min(100, sum(detail["score"] for detail in details.values()) + sum(combo["bonus"] for combo in combos))
        return RuleResult(score, tuple(sorted(matches, key=lambda match: match.span)), combos, details)

    def analyze_message(self, text: str) -> dict:
        """Adapt the structured result to the app and risk engine's report format."""
        result = self.scan(text)
        names = [detail["name"] for detail in result.details.values() if detail["detected"]]
        return {
            **result.details,
            "summary": {
                "total_indicators_matched": len(names), "indicators_list": names,
                "aggregate_rule_score": result.score, "normalized_rule_score": result.score,
                "matches": result.matches, "combinations": result.combos,
            },
        }
