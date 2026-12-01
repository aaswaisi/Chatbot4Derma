"""Fixed messages and the reply frame (Telegram HTML)."""
import html

TELEGRAM_LIMIT = 4096
MAX_ANSWER_CHARS = 3500

# Unchanged from the paper version (app/bot.py).
WAIT = "🔍  جاري تحليل استفسارك يرجى الانتظار ..."
WELCOME = "مرحباً بك في روبوت الأمراض الجلدية! أرسل وصفاً أو سؤالاً عن الأعراض لتلقي تحليل طبي مبدئي."

TEXT_ONLY = ("يمكنني قراءة الرسائل النصية فقط. يُرجى كتابة سؤالك.\n"
             "I can only read text messages. Please type your question.")
DISCLAIMER = {
    "en": "This is general information, not a diagnosis. Please see a doctor.",
    "ar": "هذه معلومات عامة وليست تشخيصاً. يُرجى مراجعة الطبيب.",
}
NO_INFO = {
    "en": ("Sorry, I don't have information about that. I can help with questions about skin conditions: "
           "name the condition or describe the symptoms."),
    "ar": ("عذراً، لا تتوفر لدي معلومات عن ذلك. يمكنني المساعدة في الأسئلة المتعلقة بالأمراض الجلدية: "
           "اذكر اسم الحالة أو صف الأعراض."),
}
UNSURE = {
    "en": ("I couldn't find a clear match for your question. Please write the name of the condition, "
           "for example: acne, eczema or psoriasis."),
    "ar": "لم أجد تطابقاً واضحاً لسؤالك. يُرجى كتابة اسم الحالة، مثل: حب الشباب أو الأكزيما أو الصدفية.",
}
URGENT = {
    "en": ("🚨 This may be an emergency. Please call your local emergency number or go to the nearest "
           "emergency department now."),
    "ar": "🚨 قد تكون هذه حالة طارئة. يُرجى الاتصال بالإسعاف أو التوجه إلى أقرب قسم طوارئ فوراً.",
}
APOLOGY = {
    "en": "Sorry, I couldn't prepare an answer right now. Please try again in a moment.",
    "ar": "عذراً، تعذّر تجهيز الإجابة الآن. يُرجى المحاولة بعد قليل.",
}


SLOW_DOWN = {
    "en": "You have reached the message limit for now. Please try again later.",
    "ar": "وصلت إلى الحد المسموح من الرسائل حالياً. يُرجى المحاولة لاحقاً.",
}
GREETING = {
    "en": "Hello! I can help with questions about skin, hair and nail conditions. "
          "Name a condition or describe your symptoms.",
    "ar": "أهلاً بك! يمكنني المساعدة في أسئلة الأمراض الجلدية ومشاكل الشعر والأظافر. اذكر اسم الحالة أو صف الأعراض.",
}
THANKS = {
    "en": "You're welcome! Take care. If you have another question about skin, hair or nails, I'm here.",
    "ar": "العفو! أتمنى لك دوام الصحة والعافية. إذا كان لديك سؤال آخر عن الجلد أو الشعر أو الأظافر فأنا هنا.",
}


def _frame(outcome, answer: str, show_source: bool) -> str:
    if not show_source:                             # plain reply: the answer and the disclaimer
        return f"{html.escape(answer)}\n\nℹ️ {DISCLAIMER[outcome.lang]}"
    head = ""
    if outcome.title and show_source:               # no title when the model did not name its source
        category = f"📚 التصنيف: {html.escape(outcome.category)}\n" if outcome.category else ""
        head = f"🩺 العنوان: <b>{html.escape(outcome.title)}</b>\n{category}\n"
    return (f"{head}"
            f"📝 الإجابة: {html.escape(answer)}\n\n"
            f"ℹ️ {DISCLAIMER[outcome.lang]}")


def render(outcome, show_source: bool = True) -> str:
    """The message to send for an Outcome, never longer than Telegram allows.

    show_source=False sends the answer alone: no title and category lines of the article it came from, no label.
    """
    if outcome.kind == "no_info":
        return (UNSURE if outcome.gate == "unsure" else NO_INFO)[outcome.lang]
    if outcome.kind == "urgent":
        return URGENT[outcome.lang]
    if outcome.kind in ("greeting", "thanks"):
        return (GREETING if outcome.kind == "greeting" else THANKS)[outcome.lang]
    if outcome.kind != "answer":
        return APOLOGY[outcome.lang]
    answer = outcome.answer
    if len(answer) > MAX_ANSWER_CHARS:
        answer = answer[:MAX_ANSWER_CHARS].rstrip() + "…"
    text = _frame(outcome, answer, show_source)
    while len(text) > TELEGRAM_LIMIT:               # escaping can lengthen the answer: cut the raw text further
        core = answer.rstrip("…")
        answer = core[:len(core) - max(1, (len(text) - TELEGRAM_LIMIT) // 5)].rstrip() + "…"
        text = _frame(outcome, answer, show_source)
    return text
