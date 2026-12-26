import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Ensure NLTK resources are available (download if missing)
try:
    _ = stopwords.words('english')
except LookupError:
    nltk.download('stopwords')

STOP_WORDS = set(stopwords.words('english'))
STEMMER = PorterStemmer()

def clean_text(text: str) -> str:
    """Basic text cleaning pipeline.

    Steps:
    1. Lowercase
    2. Remove non‑alphabetic characters (retain spaces)
    3. Tokenize by whitespace
    4. Remove stopwords
    5. Stem each token
    6. Re‑join tokens into a cleaned string
    """
    if not isinstance(text, str):
        return ''
    # Lowercase
    text = text.lower()
    # Remove URLs, emails, numbers, and punctuation (keep spaces)
    text = re.sub(r"http[s]?://\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    # Tokenize
    tokens = text.split()
    # Remove stopwords and stem
    cleaned_tokens = [STEMMER.stem(tok) for tok in tokens if tok not in STOP_WORDS]
    return " ".join(cleaned_tokens)
