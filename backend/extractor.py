import nltk
import ssl

# Bypass SSL verification for NLTK downloads if needed
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

def extract_claims(text: str) -> list[str]:
    """
    Extracts individual atomic claims from a larger text.
    For this implementation, we use sentence tokenization as a proxy for claims.
    In a more advanced system, you might use an LLM or dependency parsing.
    """
    if not text:
        return []
        
    sentences = nltk.sent_tokenize(text)
    
    # Filter out very short sentences (e.g. "Yes.", "I agree.")
    claims = [s.strip() for s in sentences if len(s.split()) > 3]
    return claims
