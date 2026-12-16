import pytest
import requests

import yt_qa.ollama_client as oc
from yt_qa.ollama_client import OllamaClient, OllamaError


class Resp:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code, self._payload, self.text = status, payload or {}, text

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def test_chat_success(monkeypatch):
    monkeypatch.setattr(oc.requests, "post", lambda *a, **k: Resp(200, {"message": {"content": " hi [0:15] "}}))
    assert OllamaClient().chat([{"role": "user", "content": "x"}]) == "hi [0:15]"


def test_not_running(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError()

    monkeypatch.setattr(oc.requests, "post", boom)
    monkeypatch.setattr(oc.requests, "get", boom)
    with pytest.raises(OllamaError, match="not running"):
        OllamaClient().chat([])
    assert OllamaClient().is_available() is False


def test_model_missing(monkeypatch):
    monkeypatch.setattr(oc.requests, "post", lambda *a, **k: Resp(404))
    with pytest.raises(OllamaError, match="ollama pull"):
        OllamaClient(model="nope").chat([])


def test_bad_payload_and_timeout(monkeypatch):
    monkeypatch.setattr(oc.requests, "post", lambda *a, **k: Resp(200, {"unexpected": 1}))
    with pytest.raises(OllamaError):
        OllamaClient().chat([])

    def slow(*a, **k):
        raise requests.Timeout()

    monkeypatch.setattr(oc.requests, "post", slow)
    with pytest.raises(OllamaError, match="timed out"):
        OllamaClient().chat([])


def test_list_models(monkeypatch):
    monkeypatch.setattr(oc.requests, "get", lambda *a, **k: Resp(200, {"models": [{"name": "b"}, {"name": "a"}]}))
    assert OllamaClient().list_models() == ["a", "b"]
