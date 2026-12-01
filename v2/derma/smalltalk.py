"""Greetings and thanks: recognised by their words, answered with a fixed line, never searched."""
import re

_MARKS = re.compile(r"[ً-ْٰـ]")     # Arabic vowel marks and the stretching dash
_ALEF = re.compile(r"[أإآٱ]")
_LETTERS = re.compile(r"[^\W\d_]+")
MAX_WORDS = 6

# Written the way _words() leaves them: no vowel marks, plain alef, ه for ة, ي for ى.
_GREETING_WORDS = set("""
مرحبا مرحبتين اهلا اهلين هلا هلو هاي سلام السلام
hi hello hey hiya greetings salam salaam marhaba
""".split())
_THANKS_WORDS = set("""
شكرا شكر مشكور مشكوره مشكورين يسلمو يسلموا تسلم تسلمي يعطيك ممنون ممنونك جزاك ثانكس ميرسي
thanks thank thx ty tysm cheers
""".split())
# For a longer message (smalltalk_word) the lists are narrower, because everyday words look like small talk:
# "هلأ" (now) is written like "هلا", "هاي" is also "this / these", "يعطيك" is also "gives you", and "thank",
# "hi" or "hey" turn up inside sentences. A greeting counts as the first word or as a pair, thanks anywhere.
_GREETING_FIRST = set("مرحبا مرحبتين اهلا اهلين هلو hi hello hey hiya greetings salam salaam marhaba".split())
_GREETING_PAIRS = {("good", "morning"), ("good", "evening"), ("good", "afternoon"), ("good", "day"),
                   ("صباح", "الخير"), ("مساء", "الخير"), ("صباح", "النور"), ("مساء", "النور"),
                   ("السلام", "عليكم"), ("سلام", "عليكم")}
_THANKS_ANYWHERE = set("شكرا مشكور مشكوره مشكورين يسلمو يسلموا ممنون ممنونك ثانكس ميرسي thanks thx tysm".split())
_THANKS_PAIRS = {("thank", "you"), ("thank", "u"), ("جزاك", "الله"), ("يعطيك", "العافيه"), ("يعطيكم", "العافيه"),
                 ("يعطيك", "الصحه"), ("تسلم", "ايدك"), ("تسلم", "ايديك"), ("تسلمي", "ايدك")}
_GREETING = _GREETING_WORDS | set("عليكم صباح مساء الخير النور كيفك كيف حالك شلونك اخبارك morning evening afternoon how".split())
_THANKS = _THANKS_WORDS | set("تمام اوكي اوك ماشي ممتاز السلامه باي وداعا ok okay great perfect bye goodbye".split())
_FILLER = set("""
دكتور دكتوره يا كتير كثير جزيلا جدا لك الك لكم حبيبي ورحمه الله وبركاته خير خيرا العافيه علي المعلومات المعلومه
المساعده الاجابه و مع الف
doc doctor dr you very much so a lot there again good are for the your help info information answer and
""".split())
_KNOWN = _GREETING | _THANKS | _FILLER


def _words(text: str) -> list[str]:
    text = _ALEF.sub("ا", _MARKS.sub("", text.lower())).replace("ة", "ه").replace("ى", "ي")
    return _LETTERS.findall(text)


def smalltalk(text: str) -> str | None:
    """"thanks" or "greeting" when the message is nothing but that (at most six words), else None.

    One word outside the lists makes it a question: "شكرا، بس شو علاج حب الشباب؟" is searched as usual.
    """
    words = _words(text)
    if not words or len(words) > MAX_WORDS or any(word not in _KNOWN for word in words):
        return None
    if any(word in _THANKS for word in words):
        return "thanks"
    return "greeting" if any(word in _GREETING for word in words) else None


def smalltalk_word(text: str) -> str | None:
    """"thanks" or "greeting" when the message holds such a word among others, else None.

    Only for a message already found to be off topic: "thanks a lot, that was really helpful!" deserves
    "you're welcome", not "I have no information about that".
    """
    words = _words(text)
    pairs = set(zip(words, words[1:]))
    if _THANKS_ANYWHERE.intersection(words) or _THANKS_PAIRS & pairs:
        return "thanks"
    if words[:1] and words[0] in _GREETING_FIRST or _GREETING_PAIRS & pairs:
        return "greeting"
    return None
