from derma.memory import RateLimiter, TopicMemory


def test_topic_is_remembered_per_chat_until_it_expires():
    m = TopicMemory(ttl=600)
    assert m.get("a", now=0) == ""
    m.set("a", "Scabies", now=100)
    assert m.get("a", now=699) == "Scabies" and m.get("b", now=200) == ""
    assert m.get("a", now=701) == ""                    # ten minutes after it was set
    m.set("a", "Acne", now=800)
    assert m.get("a", now=900) == "Acne"


def test_topic_memory_stays_small():
    m = TopicMemory(ttl=600, max_chats=3)
    for i in range(5):
        m.set(i, f"T{i}", now=i)
    assert len(m) == 3 and m.get(4, now=5) == "T4" and m.get(0, now=5) == ""


def test_rate_limit_per_chat_window():
    r = RateLimiter(per_window=3, window=60, per_day=0, total_per_day=0)
    assert [r.allow("a", now=t) for t in (0, 1, 2, 3)] == [True, True, True, False]
    assert r.allow("b", now=3) is True                  # another chat is not affected
    assert r.allow("a", now=61) is True                 # the first message has left the window


def test_rate_limit_per_chat_day_and_total():
    r = RateLimiter(per_window=0, window=60, per_day=2, total_per_day=3)
    assert [r.allow("a", now=t) for t in (0, 1000, 2000)] == [True, True, False]
    assert r.allow("b", now=2001) is True and r.allow("c", now=2002) is False     # the day's total is reached
    assert r.allow("c", now=86401) is True              # a day after the first message


def test_rate_limit_off():
    r = RateLimiter(per_window=0, window=60, per_day=0, total_per_day=0)
    assert all(r.allow("a", now=0) for _ in range(500))


def test_rate_limiter_forgets_chats_that_went_quiet():
    # code review 2026-12-01: the old clean-up kept every chat that had ever asked one question
    r = RateLimiter(per_window=5, window=60, per_day=0, total_per_day=0)
    for chat in range(3000):
        assert r.allow(chat, now=chat)                  # one question each, over fifty minutes
    assert r.allow("late", now=2 * 86400)               # two days later
    assert len(r) == 1


def test_a_refused_chat_is_still_refused_after_the_clean_up():
    r = RateLimiter(per_window=0, window=60, per_day=1, total_per_day=0)
    for chat in range(1500):
        r.allow(chat, now=1000)
    assert r.allow(7, now=5000) is False and r.allow(7, now=1000 + 86401) is True
