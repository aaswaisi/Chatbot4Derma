from derma.lang import detect_lang


def test_detect_lang():
    assert detect_lang("What is scabies?") == "en"
    assert detect_lang("ما هو الجرب؟") == "ar"
    assert detect_lang("ما هو علاج eczema") == "ar"
    assert detect_lang("") == "en" and detect_lang("👍") == "en"
