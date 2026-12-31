import re

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "for", "and", "or",
    "do", "does", "did", "how", "what", "when", "where", "which", "who", "can", "i", "my", "me",
    "it", "its", "with", "at", "by", "from", "that", "this", "there", "if", "as", "we", "you",
}


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    if drop_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks
