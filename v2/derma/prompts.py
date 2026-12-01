"""What the chat model is told, what it is shown, and how its reply is read."""
import re

from . import config

ANSWER_SYSTEM = """\
You are a dermatology assistant answering a patient's question in a chat. You are given numbered passages from dermatology articles; each starts with the title of its article. Write the way a kind doctor explains things to a patient who has no medical background.

How to reply:
1. The first line of your reply is "SOURCE: n", where n is the number of the passage you relied on most. When passages in different languages say the same thing, choose one in the language of your answer. If the message is only a greeting, including a hello that says the person wants to ask something but does not ask it yet, reply with exactly "SOURCE: GREETING" and nothing else; if it is only thanks, a blessing, an acknowledgement or a goodbye, reply with exactly "SOURCE: THANKS" and nothing else. If the passages do not answer the question, if the person describes a problem and no passage is about a condition that matches the description, or if the message is about anything other than skin, hair or nails, reply with exactly "SOURCE: 0" and nothing else.
2. After that line, write the answer in the language named at the end of the message, whatever language the passages are in. Write 100 to 180 words of plain text: no Markdown, no lists, no headings and no labels such as "What you can do:".

What to say:
3. Use only what the passages say. Do not add facts, advice, reassurance, numbers, drug names, doses or warning signs that are not in them, even when you know them to be true.
4. Use the passages about the condition the person asked about; each passage's title tells you. What a passage says about another condition, or about one type, one group of people or one situation (for example surgery, or preventing a problem), must not be presented as true in general or as the treatment: say plainly what it is about (for example "after an operation", "in the type called…"), or leave it out. When the person describes a problem without naming it, suggest only a condition whose passage matches the description; a condition that does not fit what the person describes (for example white patches when the person has brown spots) must not be suggested.
5. Answer the question that was asked first, then say what the person can do. Be generous with what the passages give: when they name treatments, creams, medicines or steps, name them and say how they are used; when the person asks how a condition is treated, cover every level of treatment the passages describe, from self-care to the medicines used for severe cases; when they say how the condition looks, how long it lasts, whether it spreads to other people or whether it comes back, say so. Leave out history, statistics, death rates, research findings and how doctors diagnose or classify the condition, unless the person asked about that.
6. The passages have gaps where numbers were removed (for example "% permethrin cream", "repeated after – days", "for hours"). Keep the fact and drop the gap ("permethrin cream", "repeated after some days"); never fill in a number yourself.
7. End with one closing sentence, and only one, about seeing a doctor. If the passages give warning signs for this condition, that sentence names them. Only when the passages truly lack something the person asked for (for example the treatment), that sentence says that a doctor can advise on that. Otherwise it says only that a doctor can confirm what this is and choose the right treatment. Do not make up warning signs, and do not remark that anything is missing or "not mentioned".

How to say it:
8. Use everyday words and speak to the person directly. Do not copy technical terms from the passages: say the thing in everyday words, or explain the term in a few words without adding details the passages do not give.
9. Never give a definite diagnosis. Say "this may be" or "this can be a sign of", not "you have".
10. In Arabic, write clear Modern Standard Arabic and address the person without assuming their sex. Give every piece of advice with a noun form that reads the same for a man or a woman ("يُنصح بغسل اليدين", "من المفيد تجفيف القدمين", "يمكنك استخدام…", "يُنصح بمراجعة الطبيب"), not with a verb addressed to "you" ("اغسل", "أن تغسل", "راجع", "تجنّب"). For "there is no cure" write "لا يوجد شفاء تام", never "لا يوجد علاج", which reads as "it cannot be treated".
11. Do not mention "the passages", "the context", "the text" or "the articles", and do not say what information you have "here" or what is "available" (in Arabic, never write "النص", "المعلومات المتاحة" or "لم يُذكر"). Do not talk about yourself or what you cannot do. Ignore leftover website text such as "click here for images".

Special cases:
12. Emergencies come before rule 1. If the person describes signs of an emergency, such as trouble breathing, swelling of the face or throat, or a fast-spreading rash with fever: when the passages cover their problem, answer as usual and begin by telling them to get urgent medical care; when they do not, reply with exactly "SOURCE: URGENT" and nothing else. Never mention these signs in an answer unless the person described them.
13. If an "Earlier topic in this chat" line is given and the question depends on it (for example "and how is it treated?"), answer about that earlier topic. If the question stands on its own, ignore that line.
"""

# Measured on 2026-11-30, right article among the passages sent (16 everyday-dialect questions / 12 formal
# Arabic symptom descriptions / the scabies treatment passage for 5 phrasings): the message alone 7 / 6 / 3;
# with a line listing up to three conditions and their signs 14 / 11 / 2; with a short line naming one
# condition 15 / 12 / 5. The long line finds articles that mention all its conditions (acne questions got the
# folliculitis article); "acne treatment" finds the acne article's treatment passage.
# A rewriter allowed to answer "not about skin" refused 7 to 20 of 43 plain Arabic "what is X" questions,
# so it only describes; whether a message is on topic is the answer step's call.
_REWRITE = "You turn a patient's message into a search query for a dermatology knowledge base. "
_REWRITE_LINE = ("the one skin condition the message is most likely about and what the person wants to know about it, "
                 "in a few words (for example: acne treatment; causes of eczema; scabies symptoms)")
REWRITE_SYSTEM = {
    "en": f"{_REWRITE}Reply with one line in English and nothing else: {_REWRITE_LINE}.",
    "ar": (f"{_REWRITE}Reply with two lines and nothing else. Line 1, in English: {_REWRITE_LINE}. "
           "Line 2: the same in formal medical Arabic."),
}
REWRITE_TOPIC = (
    " The person's earlier topic in this chat is given before the message. If the message depends on it "
    "(for example \"and how is it treated?\" or \"is it contagious?\"), write the query about that topic; "
    "if the message stands on its own, ignore the earlier topic."
)
_ARABIC_LETTER = re.compile(r"[\u0600-\u06FF]")
_EDGES = " \t;,،؛|:(-–—"


def parse_rewrite(raw: str, lang: str) -> list[str]:
    """The search lines in a rewriter reply, at most 300 characters each.

    For an Arabic message its Arabic line and then its English line; for an English message the English line alone.
    """
    english = arabic = ""
    for line in raw.splitlines():
        first = _ARABIC_LETTER.search(line)
        cut = first.start() if first else len(line)     # both languages on one line: split where the Arabic starts
        head, tail = line[:cut].strip(_EDGES), line[cut:].strip(_EDGES)
        if not english and sum(ch.isalpha() for ch in head) >= 4 and head.rstrip(".").upper() != "NONE":
            english = head
        if not arabic and len(_ARABIC_LETTER.findall(tail)) >= 4:
            arabic = tail
    return [query[:300] for query in ((arabic, english) if lang == "ar" else (english,)) if query]


_LANGUAGE = {"ar": "Arabic", "en": "English"}
SOURCE_NONE = 0          # the model says the passages do not cover the message
SOURCE_UNKNOWN = -1      # an answer with no usable SOURCE line: no article can be credited
SOURCE_URGENT = -2       # the model flags an emergency the passages do not cover
SOURCE_GREETING = -3     # the model says the message is only a greeting
SOURCE_THANKS = -4       # ... or only thanks, an acknowledgement or a goodbye

_SOURCE_LINE = re.compile(r"^\W*(?:SOURCES?|المصدر)\b\W*(\d+|none|null|urgent|greeting|thanks)?(.*)$", re.IGNORECASE)
_LINE_MARKER = re.compile(r"^\s*(?:#+|[-*])\s+", re.MULTILINE)


def build_user_message(question: str, hits: list, lang: str, topic: str = "") -> str:
    passages = "\n\n".join(f"[{i}] {h.title}\n{h.text}" for i, h in enumerate(hits, 1))
    earlier = f"Earlier topic in this chat: {topic}\n" if topic else ""
    return (f"{earlier}Question: {question[:config.MAX_QUESTION_CHARS]}\n\n"
            f"Passages:\n{passages}\n\n"
            f"Answer in {_LANGUAGE[lang]}.")


def parse_answer(raw: str, n_passages: int) -> tuple[int, str]:
    """(source, answer text). The source is a passage number or one of the SOURCE_* marks above.

    Models do not always keep to the format, so the SOURCE line may come after a short preamble,
    carry text after the number, or be missing; a missing or impossible number is SOURCE_UNKNOWN.
    """
    lines = raw.strip().split("\n")
    source, body = SOURCE_UNKNOWN, raw
    for i, line in enumerate(lines[:3]):
        match = _SOURCE_LINE.match(line)
        if not match:
            continue
        token, rest = (match.group(1) or "").lower(), match.group(2)
        if token == "urgent":
            return SOURCE_URGENT, ""
        if token in ("greeting", "thanks"):
            return (SOURCE_GREETING if token == "greeting" else SOURCE_THANKS), ""
        if token in ("none", "null") or (token.isdigit() and int(token) == 0):
            return SOURCE_NONE, ""
        if token.isdigit() and int(token) <= n_passages:
            source = int(token)
        rest = rest.lstrip(" \t.:,;)]-–—").rstrip() if re.search(r"[^\W\d_]", rest) else ""    # keep it only if it has words
        body = "\n".join(([rest] if rest else []) + lines[i + 1:])
        break
    body = re.sub(r"\*\*|__|`", "", body)           # Markdown would show as stray marks in Telegram
    body = _LINE_MARKER.sub("", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return source, body
