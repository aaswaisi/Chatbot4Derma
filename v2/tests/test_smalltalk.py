import pytest

from derma.smalltalk import smalltalk, smalltalk_word


@pytest.mark.parametrize("text", [
    "شكرا", "شكراً", "شكرا دكتور", "شكرًا جزيلاً لك", "يسلمو", "يعطيك العافية", "جزاك الله خير", "تمام شكرا", "تمام",
    "مع السلامة", "thanks", "Thank you!", "Thank you very much", "thanks a lot doc 😂", "thx", "ok", "bye",
])
def test_thanks(text):
    assert smalltalk(text) == "thanks"


@pytest.mark.parametrize("text", [
    "مرحبا", "مرحباً", "أهلاً", "السلام عليكم", "السلام عليكم ورحمة الله وبركاته", "هاي", "صباح الخير", "كيف حالك",
    "hi", "Hi", "Hello!", "hey doc", "good morning", "how are you?",
])
def test_greeting(text):
    assert smalltalk(text) == "greeting"


@pytest.mark.parametrize("text", [
    "شكرا، بس شو علاج حب الشباب؟", "مرحبا عندي حبوب في وجهي", "ما هو الجرب؟", "السلام داء جلدي", "طيب شو العلاج",
    "hi, what is acne?", "thanks, and how is scabies treated?", "acne", "good", "doctor", "😂", "", "123",
    "شكرا " * 7,
])
def test_a_question_is_not_small_talk(text):
    assert smalltalk(text) is None


@pytest.mark.parametrize("text, kind", [
    ("Good morning, I hope you are doing well", "greeting"),        # no single greeting word, the pair is one
    ("صباح الخير دكتور، إن شاء الله تكون بخير", "greeting"),
    ("مساء النور يا جماعة الخير كلكم", "greeting"),
    ("thanks a lot, that was really helpful!", "thanks"),
    ("hello and thank you for everything today", "thanks"),         # thanks wins
    ("What will the weather be like tomorrow morning?", None),      # "morning" alone is not a greeting
    ("Is this a good cream for the evening?", None),
    ("كم سعر الدولار اليوم؟", None),
])
def test_small_talk_word_in_a_longer_message(text, kind):
    assert smalltalk_word(text) == kind


@pytest.mark.parametrize("text", [
    "كيف بعالجها هلأ؟",                              # "now" in Levantine is written like "hello"
    "هلا شو لازم أعمل",
    "هاي الحبوب شو علاجها",                          # "these" in Levantine is written like "hi"
    "شو هاي البقع؟",
    "الدكتور قال يعطيك دوا للحكة",                   # "gives you", not "may God give you health"
    "تسلم الدوا من الصيدلية",
    "thank god the rash is gone, will it come back?",
    "is it ok to say hi to someone with chickenpox?",
    "he said hey that looks like ringworm",
])
def test_everyday_words_are_not_read_as_small_talk(text):
    # code review 2026-12-01: these dropped the follow-up topic and could get the greeting reply
    assert smalltalk_word(text) is None


@pytest.mark.parametrize("text, kind", [
    ("hi there, is anyone available to help me?", "greeting"),
    ("مرحبا، بدي أسألك عن موضوع بسيط بالبشرة", "greeting"),
    ("السلام عليكم دكتور، كيف حالك اليوم؟", "greeting"),
    ("دكتور السلام عليكم ورحمة الله", "greeting"),
    ("الله يعطيك الصحة، سلملي عالتعب", "thanks"),
    ("يعطيك العافية دكتور، المعلومة كتير فادتني", "thanks"),
    ("ok got it, thank you for explaining", "thanks"),
    ("تمام فهمت عليك، شكرا كتير إلك", "thanks"),
])
def test_real_small_talk_is_still_found(text, kind):
    assert smalltalk_word(text) == kind
