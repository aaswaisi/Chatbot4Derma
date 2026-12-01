import csv
import os

import pytest

from derma import config
from derma.data import clean_text, load_articles

LONG_VARIANT = "Acne causes spots on the face and back. " * 12
SHORT_VARIANT = "Acne causes spots on the face. " * 8
SCABIES_AR = "الجرب مرض جلدي يسبب حكة شديدة في الليل. " * 10


@pytest.fixture
def tmp_csv(tmp_path):
    rows = [
        ["Acne", "Dr A", "Follicular disorder", SHORT_VARIANT.strip()],
        ["Acne", "Dr A", "Follicular disorder", LONG_VARIANT.strip()],
        ["Acne", "Dr A", "Follicular disorder", LONG_VARIANT.strip()],
        ["الجرب", "Dr B", "الإصابات", SCABIES_AR.strip()],
        ["", "Dr C", "Other", "A row without a title. " * 20],
        ["سعفة", "Dr D", "الالتهابات", "#VALUE!"],
    ]
    path = tmp_path / "data.csv"
    with open(path, "w", encoding="windows-1256", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Title", "Author", "Categories", "Content"])
        w.writerows(rows)
    return str(path)


def test_clean_text_removes_image_links():
    assert clean_text("Itchy rash. Click here for more images of vitiligo. End") == "Itchy rash. vitiligo. End"
    assert clean_text("A.  See more images of moles B") == "A. moles B"
    assert clean_text("نص. انقر هنا لمشاهدة صور البهاق.") == "نص. البهاق."
    assert clean_text("نص شاهد المزيد من صور الشامات") == "نص الشامات"
    assert clean_text("نص. انقر هنا لمشاهدة الصور. تابع") == "نص. تابع"


def test_one_article_per_title_longest_variant(tmp_csv):
    arts = load_articles(tmp_csv)
    assert [a.title for a in arts] == ["Acne", "الجرب"]
    assert arts[0].content == LONG_VARIANT.strip() and arts[0].number == 0 and arts[0].lang == "en"
    assert arts[0].author == "Dr A" and arts[0].category == "Follicular disorder"
    assert arts[1].lang == "ar" and arts[1].category == "الإصابات" and arts[1].number == 1


@pytest.mark.skipif(not os.path.exists(config.DATASET_PATH), reason="dataset missing")
def test_real_dataset():
    arts = load_articles(config.DATASET_PATH)
    assert len(arts) == 429
    assert sum(a.lang == "ar" for a in arts) == 214 and sum(a.lang == "en" for a in arts) == 215
    assert all(len(a.content) >= 200 for a in arts) and not any("#VALUE!" == a.content for a in arts)
    assert [a.number for a in arts] == list(range(429))
    assert not any("Click here for more images" in a.content or "See more images" in a.content for a in arts)


AD_EN = ('(function(w,d,s,i)<sub>w.ldAdInit=w.ldAdInit||[];w.ldAdInit.push({slot:,size:[, ],id:"ld--"</sub>);'
         'if(!d.getElementById(i))<sub>var j=d.createElement(s),p=d.getElementsByTagName(s)[];j.async=true;'
         'j.src="//cdn2.lockerdomecdn.com/_js/ajs.js";j.id=i;p.parentNode.insertBefore(j,p);</sub>})'
         '(window,document,"script","ld-ajs");')
AD_AR = ('(دالة (w، d، s، i) <sub>w.ldAdInit = w.ldAdInit ||[]؛ w.ldAdInit.push ({الفتحة:، الحجم: [، ]، المعرف: "ld--"</sub>)؛ '
         'إذا لم يكن (d.getElementById (i)) <sub>var j = d.createElement(s)، p = d.getElementsByTagName(s) []؛ j.async = true؛ '
         'j.src="//cdn2.lockerdomecdn.com/_js/ajs.js"؛ j.id = i؛ p.parentNode.insertBefore (j، p)؛</sub>}) '
         '(نافذة، مستند، "النص البرمجي"، "ld-ajs")؛')


def test_clean_text_removes_the_advert_script():
    assert clean_text(f"Shampoo helps. {AD_EN} Topical antibiotics help.") == "Shampoo helps. Topical antibiotics help."
    assert clean_text(f"الشامبو مفيد. {AD_AR} المضادات الحيوية الموضعية.") == "الشامبو مفيد. المضادات الحيوية الموضعية."


def test_clean_text_keeps_ordinary_brackets():
    text = "The function (of the skin) is protection. Use (w, d, s, i) rarely."
    assert clean_text(text) == text
