"""The dataset as cleaned articles, one per title. Needs pandas (index build only)."""
import re
from dataclasses import dataclass

from . import config
from .lang import detect_lang

# Scraped "more images" links. The dataset has no line breaks, so only the
# lead-in words can be removed; the condition name that follows stays.
_LEAD_INS = re.compile(
    r"(?:Click here for (?:more )?images|See more images)(?: of\b)?\.?"
    r"|انقر هنا (?:لمزيد من|لمشاهدة|للحصول على) (?:ال)?صور(?!\w)\.?"
    r"|شاهد المزيد من (?:ال)?صور(?!\w)\.?",
    re.IGNORECASE,
)
# An advert loader that was scraped with two articles (and machine-translated with the Arabic one).
_AD_SCRIPT = re.compile(
    r"\((?:function|دالة)\s*\(\s*w\s*[,،]\s*d\s*[,،]\s*s\s*[,،]\s*i\s*\).{0,700}?ld-ajs[\"'”]?\s*\)\s*[;؛]?",
    re.DOTALL,
)


@dataclass(frozen=True)
class Article:
    number: int
    title: str
    category: str
    author: str
    lang: str
    content: str


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", _LEAD_INS.sub(" ", _AD_SCRIPT.sub(" ", text))).strip()


def load_articles(csv_path: str) -> list[Article]:
    import pandas as pd

    df = pd.read_csv(csv_path, encoding="windows-1256").dropna(subset=["Title", "Content"])
    longest = {}                                    # title -> row of its longest content; dict keeps first-seen order
    for row in df.itertuples(index=False):
        best = longest.get(row.Title)
        if best is None or len(row.Content) > len(best.Content):
            longest[row.Title] = row
    articles = []
    for title, row in longest.items():
        content = clean_text(row.Content)
        if len(content) < config.MIN_ARTICLE_CHARS:
            continue                                # e.g. the five "#VALUE!" rows
        text = lambda v: "" if pd.isna(v) else str(v).strip()
        articles.append(Article(len(articles), title, text(row.Categories), text(row.Author),
                                detect_lang(title), content))
    return articles
