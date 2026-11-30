import html
import re
import unicodedata
from dataclasses import dataclass

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# We import PorterStemmer for text normalization (stemming)
# E.g., "winning", "wins", "won" will map to their stem roots.
try:
    from nltk.stem import PorterStemmer
    _HAS_NLTK = True
except ImportError:
    _HAS_NLTK = False

class TextPreprocessor:
    """
    Reusable text preprocessing pipeline for ScamShield.
    Designed to clean noise (HTML entities, extra spaces) while preserving 
    critical scam indicators (URLs, numbers, currency symbols, and urgency punctuation).
    """
    def __init__(self, use_stemming=True):
        self.use_stemming = use_stemming and _HAS_NLTK
        if self.use_stemming:
            self.stemmer = PorterStemmer()
        else:
            self.stemmer = None
            
        # Compiled regex patterns for speed
        self.html_entities = re.compile(r'&[a-zA-Z0-9#]+;')
        self.urls = re.compile(r'https?://\S+|www\.\S+', re.IGNORECASE)
        # Keep alphanumeric words, currency symbols ($ £ € ₹), and exclamation/question marks
        self.token_pattern = re.compile(r'(?:https?://\S+|www\.\S+|\w+|[\$\£\€\₹\!\?])', re.IGNORECASE)

    def preprocess(self, text):
        """
        Preprocesses a raw string message.
        
        Parameters:
        - text (str): The raw input message.
        
        Returns:
        - str: Preprocessed, space-separated string of tokens.
        """
        if not isinstance(text, str):
            return ""
        
        # 1. Remove XML/HTML entity remnants (e.g. &lt;, &gt;, &amp;)
        text = self.html_entities.sub(' ', text)
        
        # 2. Lowercase text
        text = text.lower()
        
        # 3. Add spacing around URLs so they tokenise cleanly and don't merge with punctuation
        text = self.urls.sub(lambda m: f" {m.group(0)} ", text)
        
        # 4. Extract tokens (keeps words, numbers, currency signs, and !, ?)
        tokens = self.token_pattern.findall(text)
        
        # 5. Apply stemming to alphanumeric words (keeps URLs and special symbols intact)
        processed_tokens = []
        for token in tokens:
            # Check if token is a URL
            if token.startswith(('http://', 'https://', 'www.')):
                processed_tokens.append(token)
            elif token.isalnum() and self.use_stemming:
                processed_tokens.append(self.stemmer.stem(token))
            else:
                processed_tokens.append(token)
                
        # 6. Re-join tokens with single spaces
        cleaned_text = " ".join(processed_tokens)
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
        
        return cleaned_text

# Simple procedural wrapper for easy functional imports
def preprocess_text(text, use_stemming=True):
    preprocessor = TextPreprocessor(use_stemming=use_stemming)
    return preprocessor.preprocess(text)


_URL = re.compile(r"\b(?:https?://|www\.)[^\s<>]+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}(?:/[^\s<>]*)?", re.I)
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\s().-]*)?\d(?:[\s().-]*\d){8,13}(?!\w)")
_MONEY = re.compile(r"(?:[₹$£€]|\b(?:rs\.?|inr|usd)\s*)\s*\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s*(?:rupees?|inr|usd)\b")
_NUMBER = re.compile(r"\d+(?:[,.]\d+)*")
_WORD = re.compile(r"\b[a-z0-9]+(?:[!@$]+[a-z0-9]+)*\b")
_LEET = str.maketrans("013457!@$", "oieastias")
_MODEL_TOKEN = re.compile(r"<(?:url|phone|money|num)>|[^\W\d_]+")


def normalize_for_rules(text: str) -> str:
    """Normalize word obfuscation while leaving links and standalone digits intact."""
    text = unicodedata.normalize("NFKC", html.unescape(text)).lower()

    def normalize_words(segment: str) -> str:
        def normalize_word(match: re.Match[str]) -> str:
            word = match.group()
            if sum(character.isalpha() for character in word) < 2:
                return word
            word = word.translate(_LEET)
            return re.sub(r"([a-z])\1{2,}", r"\1\1", word)

        return _WORD.sub(normalize_word, segment)

    parts = []
    offset = 0
    for link in _URL.finditer(text):
        parts.extend((normalize_words(text[offset:link.start()]), link.group()))
        offset = link.end()
    parts.append(normalize_words(text[offset:]))
    return "".join(parts)


@dataclass(frozen=True)
class ModelCleaner:
    """Serializable text preprocessor shared by both TF-IDF branches."""

    stemming: bool = False
    remove_stopwords: bool = False

    def __call__(self, text: str) -> str:
        return clean_for_model(text, self.stemming, self.remove_stopwords)


def clean_for_model(text: str, stemming: bool = False, remove_stopwords: bool = False) -> str:
    """Normalize a raw message and replace volatile values with feature tokens."""
    text = _URL.sub(" <url> ", normalize_for_rules(text))
    text = _MONEY.sub(" <money> ", text)
    text = _PHONE.sub(" <phone> ", text)
    text = _NUMBER.sub(" <num> ", text)
    tokens = _MODEL_TOKEN.findall(text)
    if remove_stopwords:
        tokens = [token for token in tokens if token not in ENGLISH_STOP_WORDS]
    if stemming:
        if not _HAS_NLTK:
            raise RuntimeError("Install NLTK to use stemming.")
        tokens = [_MODEL_STEMMER.stem(token) if token.isalpha() else token for token in tokens]
    return " ".join(tokens)


_MODEL_STEMMER = PorterStemmer() if _HAS_NLTK else None
