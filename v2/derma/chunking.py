"""Split an article into passages on sentence boundaries."""
import re

from . import config

_SENTENCE_END = re.compile(r"(?<=[.!?؟])\s+")


def _join_short(parts: list[str], min_chars: int) -> list[str]:
    """Join each passage shorter than min_chars to a neighbour: the last one backwards, any other forwards.

    A short one in the middle is usually a heading for what follows; at the end it is the tail of a list.
    """
    out, carry = [], ""
    for i, part in enumerate(parts):
        if carry:
            part, carry = f"{carry} {part}", ""
        if len(part) >= min_chars:
            out.append(part)
        elif i < len(parts) - 1:
            carry = part
        elif out:
            out[-1] = f"{out[-1]} {part}"
        else:
            out.append(part)                        # the whole text is short
    return out


def split_passages(text: str, max_chars: int = config.MAX_PASSAGE_CHARS,
                   min_chars: int = config.MIN_PASSAGE_CHARS) -> list[str]:
    """Passages of whole sentences, each up to max_chars (up to max_chars + min_chars after joining leftovers)."""
    out, cur = [], ""
    for s in _SENTENCE_END.split(text.strip()):
        while len(s) > max_chars:                   # over-long "sentence": cut at a space
            if cur:
                out.append(cur)
                cur = ""
            cut = s.rfind(" ", 0, max_chars + 1)
            if cut <= 0:
                cut = max_chars
            out.append(s[:cut].rstrip())
            s = s[cut:].lstrip()
        if not s:
            continue
        if cur and len(cur) + 1 + len(s) > max_chars:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return _join_short(out, min_chars)
