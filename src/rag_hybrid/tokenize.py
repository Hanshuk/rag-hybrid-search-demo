import re

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "of", "on", "or", "the", "to",
    "what", "when", "where", "which", "who", "why", "with",
}

_TOKEN = re.compile(r"[a-z0-9][a-z0-9_-]*")


def _stem(token: str) -> str:
    """Very light suffix stemming so limited/limit and payments/payment match."""
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    for suffix in ("ing", "ed"):
        if len(token) > 5 and token.endswith(suffix):
            return token[: -len(suffix)]
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str, *, keep_stopwords: bool = False) -> list:
    tokens = _TOKEN.findall(text.lower())
    if keep_stopwords:
        return tokens
    return [_stem(t) for t in tokens if t not in STOPWORDS]


def sentences(text: str) -> list:
    parts = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    return [p.strip() for p in parts if len(p.strip()) > 12]
