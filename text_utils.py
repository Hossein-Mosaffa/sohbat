"""Text helpers shared by several steps."""

import re

# Persian/Arabic diacritics (harakat, tanvin, shadda, sukun, superscript alef) and tatweel
DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
SAME_LETTERS = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "هٔ"})


def plain(text: str) -> str:
    """Text for searching: no diacritics, standard Persian letters, single spaces."""
    text = DIACRITICS.sub("", text.translate(SAME_LETTERS))
    return re.sub(r"[ \t]+", " ", text).strip()
