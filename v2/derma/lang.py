"""Arabic or English, by script."""
import re

_ARABIC = re.compile(r"[؀-ۿ]")


def detect_lang(text: str) -> str:
    return "ar" if _ARABIC.search(text) else "en"


_LATIN_RUN = re.compile(r"[A-Za-z][A-Za-z' -]*[A-Za-z]")


def latin_name(text: str) -> str:
    """The Latin-script words inside a message ("اخبرني عن psoriasis" -> "psoriasis"); "" if under four letters."""
    name = " ".join(run.strip() for run in _LATIN_RUN.findall(text))
    return name if sum(ch.isalpha() for ch in name) >= 4 else ""
