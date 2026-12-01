"""Settings, read from the environment once at import."""
import json
import os
from pathlib import Path

_V2 = Path(__file__).resolve().parent.parent


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


DATASET_PATH = os.environ.get("DATASET_PATH", str(_V2.parent / "Dataset_Chatbot4Derma_Scraped_Articles.csv"))
MODEL_DIR = os.environ.get("MODEL_DIR", str(_V2 / "model"))
CHROMA_PATH = os.environ.get("CHROMA_PATH", str(_V2 / "chroma"))
OUT_DIR = os.environ.get("OUT_DIR", str(_V2 / "out"))

COLLECTION_NAME = "derma_v2"
MAX_PASSAGE_CHARS = 600
MIN_PASSAGE_CHARS = 100     # a shorter leftover joins its neighbour: alone it is found by its title, not its text
MIN_ARTICLE_CHARS = 200
MAX_TOKENS = 256            # embedding model input limit
FETCH_K = 30                # passages fetched per query
# Passages sent to the chat model. Measured 2026-11-30 on 44 independently written questions: 6 and 9 both bring
# the right article for all 44, and 9 carries more of it (5.7 passages of the right article instead of 3.9).
CONTEXT_PASSAGES = int(os.environ.get("CONTEXT_PASSAGES", "9"))
MAX_QUESTION_CHARS = 1000

# A best match weaker than this gets the fixed "no information" reply. Measured 2026-11-29: the weakest
# real question scores 0.815 (title test) and 0.852 (symptom test), so 0.80 blocks none of them.
SCORE_THRESHOLD = float(os.environ.get("SCORE_THRESHOLD", "0.80"))
# Search-only mode has no chat model to judge a weak match, so below this score it asks for the condition's name.
EXCERPT_MIN_SCORE = float(os.environ.get("EXCERPT_MIN_SCORE", "0.86"))

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com").strip()
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-flash").strip()
LLM_API_KEY = (os.environ.get("LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or "").strip()
_default_extra = {"thinking": {"type": "disabled"}} if "deepseek.com" in LLM_BASE_URL else {}
LLM_EXTRA_BODY = json.loads(os.environ["LLM_EXTRA_BODY"]) if os.environ.get("LLM_EXTRA_BODY") else _default_extra
LLM_TIMEOUT = 30.0
LLM_MAX_TOKENS = 1000       # an Arabic answer of 150 words can need over 600 tokens
LLM_TEMPERATURE = 0.2

QUERY_REWRITE = _flag("QUERY_REWRITE")
TOPIC_TTL_SECONDS = 600     # a chat's last answered topic is kept this long (RAM only) for follow-up questions

# The prepaid model account is what can be lost: these keep one chat, or a flood of chats, from using it up.
# Greetings and thanks are not counted. 0 switches a limit off. Measured 2026-11-30: one question costs about
# 0.05 cent off-peak (search line + answer from nine passages), so the daily total below is 25 to 50 cents at most.
RATE_LIMIT_MESSAGES = int(os.environ.get("RATE_LIMIT_MESSAGES", "15"))      # questions per chat ...
RATE_LIMIT_SECONDS = int(os.environ.get("RATE_LIMIT_SECONDS", "300"))       # ... in this many seconds
DAILY_LIMIT_PER_CHAT = int(os.environ.get("DAILY_LIMIT_PER_CHAT", "150"))
DAILY_LIMIT_TOTAL = int(os.environ.get("DAILY_LIMIT_TOTAL", "500"))         # all chats together
LOG_TEXT = _flag("LOG_TEXT")
