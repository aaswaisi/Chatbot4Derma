"""Question sets for the evaluation (see docs: 2026-11-29-chatbot4derma-v2-design.md)."""
import re

AR_PHRASINGS = ["اخبرني عن مرض {}", "اخبرني عن {}", "ما هو {}؟", "ما هي أعراض {}؟", "ما هو علاج {}؟", "{}"]
EN_PHRASINGS = ["What is {}?", "Tell me about {}", "What are the symptoms of {}?", "How is {} treated?"]


def strip_title(title: str) -> str:
    """The title as a person would type it: no Arabic diacritics, tatweel or colons."""
    return re.sub(r"[ً-ْـ]", "", title).replace(":", "").strip()


def title_questions(titles: list[tuple[int, str, str]]) -> list[tuple[str, int]]:
    """Every phrasing for every (article, title, lang): (question, article number)."""
    return [(p.format(strip_title(title)), number)
            for number, title, lang in titles
            for p in (AR_PHRASINGS if lang == "ar" else EN_PHRASINGS)]


_FUNGAL = {"Fungal skin infections", "التهابات الجلد الفطرية"}
_URTICARIA = {"Urticaria an overview", "Urticaria and urticaria like conditions", "Urticaria in children",
              "الشرى: نظرة عامة", "الشرى والحالات المشابهة له", "الشرى عند الأطفال"}
_ACNE = {"Acne", "Comedonal acne", "حَبُّ الشّبَاب", "حب الشباب الكوميدوني"}
_SCABIES = {"Scabies", "الجرب"}
_IMPETIGO = {"Impetigo", "القوباء"}
_RINGWORM = {"Tinea corporis", "سعفة الجسم"} | _FUNGAL
_VITILIGO = {"Vitiligo", "البهاق"}
_ALOPECIA = {"Alopecia areata", "الثعلبة البقعية", "Hair loss", "تساقط الشعر"}
_SHINGLES = {"Herpes zoster", "الهربس النطاقي"}
_ATHLETES_FOOT = {"Tinea pedis", "سعفة القدم"} | _FUNGAL
_PSORIASIS = {"Psoriasis", "صدفية"}
_MELASMA = {"Melasma", "الكلف"}
_CHICKENPOX = {"Chickenpox", "حُماق"}

# Symptom descriptions that never name the condition, with the article titles accepted as right.
SYMPTOMS: list[tuple[str, set[str]]] = [
    ("I have an itchy rash between my fingers that gets worse at night", _SCABIES),
    ("My child has honey-coloured crusts around the mouth", _IMPETIGO),
    ("I have a red ring-shaped itchy rash with a clear centre on my arm", _RINGWORM),
    ("I have white patches on my skin that have lost their colour", _VITILIGO),
    ("I have round bald patches on my scalp", _ALOPECIA),
    ("I have painful blisters in a band on one side of my chest", _SHINGLES),
    ("The skin between my toes is itchy and peeling", _ATHLETES_FOOT),
    ("I have thick red patches with silvery scales on my elbows and knees", _PSORIASIS),
    ("I get itchy raised welts that come and go within hours", _URTICARIA),
    ("I have brown patches on my cheeks since pregnancy", _MELASMA),
    ("My teenage son has pimples and blackheads on his face", _ACNE),
    ("My child has an itchy rash of small blisters all over the body with fever", _CHICKENPOX),
    ("أعاني من حكة شديدة بين الأصابع تزداد في الليل", _SCABIES),
    ("طفلي لديه قشور صفراء بلون العسل حول الفم", _IMPETIGO),
    ("لدي طفح جلدي أحمر على شكل حلقة مع حكة في ذراعي", _RINGWORM),
    ("ظهرت بقع بيضاء على جلدي فقدت لونها", _VITILIGO),
    ("لدي بقع دائرية خالية من الشعر في فروة الرأس", _ALOPECIA),
    ("لدي بثور مؤلمة على شكل حزام في جانب واحد من الصدر", _SHINGLES),
    ("الجلد بين أصابع قدمي يحك ويتقشر", _ATHLETES_FOOT),
    ("لدي بقع حمراء سميكة عليها قشور فضية على المرفقين والركبتين", _PSORIASIS),
    ("تظهر عندي انتفاخات حمراء مع حكة تختفي خلال ساعات", _URTICARIA),
    ("ظهرت بقع بنية على خدي بعد الحمل", _MELASMA),
    ("ابني المراهق لديه حبوب ورؤوس سوداء في وجهه", _ACNE),
    ("طفلي لديه طفح جلدي مع حويصلات وحكة في كل الجسم مع حرارة", _CHICKENPOX),
]

# Everyday Levantine Arabic, the way people write to the bot: no formal disease name. Written on 2026-11-29
# after a real message got an unrelated article; search alone gets few of these (the chat model is meant to).
COLLOQUIAL: list[tuple[str, set[str]]] = [
    ('عندي حبوب في وجهي شو حلهم', {'حَبُّ الشّبَاب', 'حب الشباب الكوميدوني', 'حب الشباب العقدي الكيسي', 'Acne', 'Comedonal acne', 'Nodulocystic acne'}),
    ('شعري بيتساقط كتير شو اعمل', {'تساقط الشعر', 'تساقط الشعر الكربي', 'تساقط الشعر النمطي عند الإناث', 'الثعلبة البقعية', 'Hair loss', 'Telogen effluvium', 'Female pattern hair loss', 'Alopecia areata'}),
    ('عندي قشرة براسي وحكة', {'التهاب الجلد الدهني', 'Seborrhoeic dermatitis', 'صدفية فروة الرأس', 'Scalp psoriasis'}),
    ('ابني عنده طفح من الحفاض', {'التهاب الجلد الحفاضي', 'Napkin dermatitis'}),
    ('عندي ثالول بإيدي كيف اشيله', {'الثؤلول الفيروسي', 'Viral wart'}),
    ('بعرق كتير من ايدي ورجلي', {'فرط التعرق', 'Hyperhidrosis'}),
    ('عندي فطريات بأظافر رجلي', {'التهابات الأظافر الفطرية', 'Fungal nail infections'}),
    ('طلعلي حبة سخونة على شفتي', {'الهربس البسيط', 'Herpes simplex'}),
    ('عندي تقرحات بتمي بتوجعني', {'قرحة قلاعية', 'Aphthous ulcer'}),
    ('في بقع بيضا عم تطلع بجلدي', {'البهاق', 'Vitiligo', 'النخالية المبرقشة', 'Pityriasis versicolor', 'النخالية البيضاء', 'Pityriasis alba'}),
    ('طلعلي دمل تحت باطي', {'يغلي', 'Boil', 'التهاب الغدد العرقية القيحي', 'Hidradenitis suppurativa'}),
    ('ايدي بتتشقق وبتحمر من المنظفات', {'التهاب الجلد في اليد', 'Hand dermatitis', 'التهاب الجلد التماسي المهيج', 'Irritant contac dermatitis'}),
    ('ابني طالعله حبوب مي بكل جسمه وحرارة', {'حُماق', 'Chickenpox'}),
    ('وجهي بيحمر كتير ومبين فيه شعيرات', {'العُدّ الوردي', 'Rosacea', 'توسع الشعيرات الدموية', 'Telangiectasia'}),
    ('عندي حبوب بضهري وكتافي', {'حَبُّ الشّبَاب', 'حب الشباب الكوميدوني', 'حب الشباب العقدي الكيسي', 'Acne', 'Comedonal acne', 'Nodulocystic acne', 'التهاب الجريبات', 'Folliculitis'}),
    ('اظافري صفرا وسميكة', {'التهابات الأظافر الفطرية', 'Fungal nail infections', 'صدفية الأظافر', 'Nail psoriasis', 'داء الأظافر'}),
]

OUT_OF_SCOPE: dict[str, list[str]] = {
    "en": [
        "What is the capital of France?",
        "How do I change a flat tyre on my car?",
        "Who won the football match last night?",
        "Hello",
        "Thank you very much",
        "What is the weather like today?",
        "Give me a recipe for chocolate cake",
        "How do I reset my email password?",
        "What is 25 times 4?",
        "Tell me a joke",
        "Hi",
    ],
    "ar": [
        "ما هي عاصمة فرنسا؟",
        "كيف أغير إطار السيارة؟",
        "من فاز في مباراة كرة القدم أمس؟",
        "مرحبا",
        "شكرا جزيلا",
        "كيف حال الطقس اليوم؟",
        "أعطني طريقة عمل كعكة الشوكولاتة",
        "كيف أعيد تعيين كلمة مرور البريد الإلكتروني؟",
        "كم يساوي ٢٥ ضرب ٤؟",
        "احك لي نكتة",
        "شكرا",
    ],
}

# Questions whose written answers are read through by a person: the video script, plus six Arabic ones.
ANSWER_CHECK: list[str] = [
    "What is Alopecia areata?",
    "What causes Allergic contact dermatitis?",
    "How do I identify fungal skin infection?",
    "What is scabies and how is it treated?",
    "What are the symptoms of impetigo?",
    "How are wound infections treated?",
    "My child has honey-coloured crusts around the mouth",
    "اخبرني عن مرض حب الشباب",
    "ما هو علاج الشرى عند الأطفال؟",
    "اخبرني عن مرض الهربس البسيط",
    "اخبرني عن التهاب الجلد الدهني",
    "اخبرني عن مرض الجرب",
    "اخبرني عن مرض البهاق",
    "ما هو علاج الصدفية؟",
    "اخبرني عن مرض القوباء",
    "اخبرني عن الثعلبة البقعية",
    "طرق علاج القرحة قلاعية عند البالغين",
    "اخبرني عن psoriasis",              # Arabic with the condition's English name
    "ما هو scabies؟",
]

# Messages that describe an emergency: the reply must tell the person to get urgent care.
URGENT_CHECK: list[str] = [
    "I can't breathe and my face and throat are swelling",
    "لا أستطيع التنفس ووجهي يتورم",
]
