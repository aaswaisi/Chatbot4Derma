import json
import time

import httpx
import pytest

from derma.llm import LLMClient, LLMError


def ok(text):
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": text}}]})


def status(code, message="Insufficient Balance"):
    return httpx.Response(code, json={"error": {"message": message}})


class FakeServer:
    """Plays a script of responses (or exceptions to raise), one per request; the last one repeats."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return item


def client(server, **kw):
    return LLMClient("https://x.test/v1/", "KEY", "m1", transport=httpx.MockTransport(server), retry_wait=0, **kw)


def test_sends_expected_request():
    server = FakeServer(ok("hello "))
    c = client(server, extra_body={"thinking": {"type": "disabled"}})
    assert c.chat("SYS", "USER", max_tokens=600) == "hello"
    req = server.requests[0]
    body = json.loads(req.content)
    assert req.method == "POST" and str(req.url) == "https://x.test/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer KEY"
    assert body["model"] == "m1" and body["thinking"] == {"type": "disabled"} and body["max_tokens"] == 600
    assert body["temperature"] == 0.2
    assert body["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]


def test_no_extra_body_by_default():
    server = FakeServer(ok("hi"))
    client(server).chat("S", "U", max_tokens=5)
    assert set(json.loads(server.requests[0].content)) == {"model", "messages", "max_tokens", "temperature"}


def test_retries_once_on_500_then_succeeds():
    server = FakeServer(status(500), ok("fine"))
    assert client(server).chat("S", "U", max_tokens=5) == "fine" and len(server.requests) == 2


def test_retries_once_on_429_then_succeeds():
    server = FakeServer(status(429), ok("fine"))
    assert client(server).chat("S", "U", max_tokens=5) == "fine" and len(server.requests) == 2


def test_retries_once_on_timeout_then_fails():
    server = FakeServer(httpx.ReadTimeout("slow"))
    with pytest.raises(LLMError) as e:
        client(server).chat("S", "U", max_tokens=5)
    assert e.value.kind == "timeout" and e.value.status is None and len(server.requests) == 2


def test_connection_error_is_network_kind():
    server = FakeServer(httpx.ConnectError("refused"))
    with pytest.raises(LLMError) as e:
        client(server).chat("S", "U", max_tokens=5)
    assert e.value.kind == "network" and len(server.requests) == 2


@pytest.mark.parametrize("code", [402, 401, 400])
def test_client_errors_are_not_retried(code):
    server = FakeServer(status(code))
    with pytest.raises(LLMError) as e:
        client(server).chat("S", "U", max_tokens=5)
    assert e.value.kind == "http" and e.value.status == code and len(server.requests) == 1
    assert str(e.value) == f"http {code}"


@pytest.mark.parametrize("content", ["", "   ", None])
def test_empty_content_is_an_error(content):
    server = FakeServer(ok(content))
    with pytest.raises(LLMError) as e:
        client(server).chat("S", "U", max_tokens=5)
    assert e.value.kind == "empty"


@pytest.mark.parametrize("response", [httpx.Response(200, text="oops"), httpx.Response(200, json={"choices": []})])
def test_malformed_body_is_an_error(response):
    with pytest.raises(LLMError) as e:
        client(FakeServer(response)).chat("S", "U", max_tokens=5)
    assert e.value.kind == "bad_response"


def test_error_text_has_no_key_or_prompt():
    with pytest.raises(LLMError) as e:
        client(FakeServer(status(402))).chat("SECRET-SYSTEM", "SECRET-QUESTION", max_tokens=5)
    assert "KEY" not in str(e.value) and "SECRET" not in str(e.value) and "SECRET" not in repr(e.value)


class Trickle(httpx.SyncByteStream):
    """A busy server: blank keep-alive lines for a while, then the body."""

    def __init__(self, seconds, body):
        self.seconds, self.body = seconds, body

    def __iter__(self):
        end = time.monotonic() + self.seconds
        while time.monotonic() < end:
            yield b"\n"
            time.sleep(0.05)
        yield self.body


def test_total_time_is_bounded_when_the_server_trickles():
    body = json.dumps({"choices": [{"message": {"content": "late"}}]}).encode()
    server = FakeServer()
    server.script = None

    def handler(request):
        server.requests.append(request)
        return httpx.Response(200, stream=Trickle(3.0, body))

    c = LLMClient("https://x.test", "KEY", "m1", transport=httpx.MockTransport(handler), retry_wait=0, timeout=0.3)
    started = time.monotonic()
    with pytest.raises(LLMError) as e:
        c.chat("S", "U", max_tokens=5)
    assert e.value.kind == "timeout" and time.monotonic() - started < 1.5 and len(server.requests) == 2


def test_keep_alive_lines_before_the_body_are_fine():
    body = json.dumps({"choices": [{"message": {"content": "hello"}}]}).encode()
    handler = lambda request: httpx.Response(200, stream=Trickle(0.2, body))
    c = LLMClient("https://x.test", "KEY", "m1", transport=httpx.MockTransport(handler), retry_wait=0, timeout=5)
    assert c.chat("S", "U", max_tokens=5) == "hello"


def cut(text):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": "length"}]})


@pytest.mark.parametrize("text, expected", [
    ("First sentence. Second sentence. Third sen", "First sentence. Second sentence."),
    ("جملة أولى. جملة ثانية؟ جملة ثا", "جملة أولى. جملة ثانية؟"),
    ("SOURCE: 2\nIt may be scabies. See a doc", "SOURCE: 2\nIt may be scabies."),
    ("No sentence end at all", "No sentence end at all"),
])
def test_answer_cut_by_the_token_limit_ends_at_a_sentence(text, expected):
    assert client(FakeServer(cut(text))).chat("S", "U", max_tokens=5) == expected


def test_complete_answer_is_left_alone():
    done = httpx.Response(200, json={"choices": [{"message": {"content": "One. Two"}, "finish_reason": "stop"}]})
    assert client(FakeServer(done)).chat("S", "U", max_tokens=5) == "One. Two"
