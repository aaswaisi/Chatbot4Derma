"""What the bot keeps about a chat, in RAM only and for a short time: no message text, nothing on disk."""
import time
from collections import deque

DAY = 86400.0
PRUNE_ABOVE = 1000          # chats: below this nothing is cleaned up
PRUNE_EVERY = 600.0         # seconds between clean-ups


class TopicMemory:
    """The article title of a chat's last answer, so "and how is it treated?" can be understood."""

    def __init__(self, ttl: float = 600.0, max_chats: int = 5000):
        self._ttl, self._max, self._topics = ttl, max_chats, {}

    def __len__(self) -> int:
        return len(self._topics)

    def get(self, chat, now: float | None = None) -> str:
        now = time.monotonic() if now is None else now
        topic, at = self._topics.get(chat, ("", 0.0))
        if topic and now - at > self._ttl:
            del self._topics[chat]
            return ""
        return topic

    def set(self, chat, topic: str, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        self._topics.pop(chat, None)                # re-inserted last: the dict stays in order of last use
        self._topics[chat] = (topic, now)
        while len(self._topics) > self._max:
            del self._topics[next(iter(self._topics))]


class RateLimiter:
    """Caps on questions: per chat in a short window, per chat in a day, and for all chats in a day. 0 = no cap."""

    def __init__(self, per_window: int, window: float, per_day: int, total_per_day: int):
        self._per_window, self._window, self._per_day, self._total = per_window, window, per_day, total_per_day
        self._chats: dict = {}                      # chat -> times of its questions in the last day
        self._all: deque = deque()
        self._pruned_at = None

    def __len__(self) -> int:
        """Chats with a question on record."""
        return len(self._chats)

    def _prune(self, now: float) -> None:
        """Drop chats whose last question is over a day old; a chat's own queue is only trimmed when it writes."""
        if len(self._chats) <= PRUNE_ABOVE or (self._pruned_at is not None and now - self._pruned_at < PRUNE_EVERY):
            return
        self._pruned_at = now
        for chat in list(self._chats):
            if now - self._chats[chat][-1] > DAY:
                del self._chats[chat]

    def allow(self, chat, now: float | None = None) -> bool:
        """True, and the question is counted; or False when one of the caps is reached."""
        if not (self._per_window or self._per_day or self._total):
            return True
        now = time.monotonic() if now is None else now
        self._prune(now)
        times = self._chats.get(chat) or deque()    # stored below, only once a question is counted
        for queue in (times, self._all):
            while queue and now - queue[0] > DAY:
                queue.popleft()
        recent = sum(1 for t in times if now - t < self._window)
        if ((self._per_window and recent >= self._per_window) or (self._per_day and len(times) >= self._per_day)
                or (self._total and len(self._all) >= self._total)):
            return False
        times.append(now)
        self._chats[chat] = times
        self._all.append(now)
        return True
