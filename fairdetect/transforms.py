"""SYNTHETIC text transformations used as a rough proxy for assistive-technology output.

These are rule-based edits applied to essays that were typed by their authors. They are
NOT recordings of dictation software, screen-reader workflows or any real assistive-
technology user, and results on them say nothing direct about those users.
"""
import random
import re

# Punctuation inside a word (don't, well-known) is kept; everything else is dropped.
_PUNCT = re.compile(r"(?<![A-Za-z0-9])[^\w\s]+|[^\w\s]+(?![A-Za-z0-9])")
_WORD = re.compile(r"[A-Za-z']+")
HOMOPHONE_RATE = 0.3

# Common English homophone confusions of the kind speech recognisers produce.
HOMOPHONES = {
    "their": "there", "there": "their", "they're": "their",
    "to": "too", "too": "to", "two": "to",
    "your": "you're", "you're": "your",
    "its": "it's", "it's": "its",
    "then": "than", "than": "then",
    "affect": "effect", "effect": "affect",
    "whether": "weather", "weather": "whether",
    "here": "hear", "hear": "here",
    "know": "no", "no": "know",
    "write": "right", "right": "write",
    "by": "buy", "buy": "by",
    "would": "wood", "our": "are", "for": "four", "new": "knew",
}


def lowercase(text, rng=None):
    return text.lower()


def strip_punctuation(text, rng=None):
    return " ".join(_PUNCT.sub(" ", text).split())


def dictation(text, rng=None):
    """Unpunctuated, uncased single stream: what raw dictation looks like when the
    speaker never says "comma" or "period"."""
    return strip_punctuation(text).lower()


def homophones(text, rng=None, rate=HOMOPHONE_RATE):
    """Swap each eligible word for a homophone with probability `rate`."""
    rng = rng or random.Random(0)

    def swap(match):
        word = match.group(0)
        other = HOMOPHONES.get(word.lower())
        if other is None or rng.random() >= rate:
            return word
        return other.capitalize() if word[0].isupper() else other

    return _WORD.sub(swap, text)


TRANSFORMS = {
    "lowercase": lowercase,
    "no_punctuation": strip_punctuation,
    "dictation": dictation,
    "homophones": homophones,
}


def apply(name, text, seed):
    """Deterministic for a given (name, text, seed)."""
    return TRANSFORMS[name](text, random.Random(f"{seed}:{name}:{text[:64]}"))
