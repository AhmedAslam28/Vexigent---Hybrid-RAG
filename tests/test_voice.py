"""Voice add-on: Twilio signature validation, /make-call auth, escalation."""

import sys
from types import SimpleNamespace

import pytest
from twilio.request_validator import RequestValidator

from conftest import ROOT

sys.path.insert(0, str(ROOT / "voice"))
import twilio_server  # noqa: E402

TOKEN = "twilio-test-token"
PUBLIC = "https://voice.example.test"


@pytest.fixture
def voice():
    twilio_server.app.config["TESTING"] = True
    twilio_server.call_limiter._hits.clear()
    twilio_server.call_limiter._all.clear()
    return twilio_server.app.test_client()


def signed(path, params):
    sig = RequestValidator(TOKEN).compute_signature(PUBLIC + path, params)
    return {"X-Twilio-Signature": sig}


# ── Signature validation ──────────────────────────────────────────────────────

@pytest.mark.parametrize("path", ["/voice-welcome", "/voice-respond", "/voice-silence"])
def test_unsigned_webhooks_rejected(voice, path):
    assert voice.post(path, data={"CallSid": "CA1"}).status_code == 403
    bad = {"X-Twilio-Signature": "not-a-real-signature"}
    assert voice.post(path, data={"CallSid": "CA1"}, headers=bad).status_code == 403


def test_signature_for_other_params_rejected(voice):
    headers = signed("/voice-welcome", {"CallSid": "CA1"})
    assert voice.post("/voice-welcome", data={"CallSid": "CA2"}, headers=headers).status_code == 403


def test_signed_webhook_accepted(voice):
    params = {"CallSid": "CA1"}
    r = voice.post("/voice-welcome", data=params, headers=signed("/voice-welcome", params))
    assert r.status_code == 200 and b"<Gather" in r.data


def test_structured_escalation_from_llm(voice, monkeypatch):
    monkeypatch.setattr(twilio_server, "retrieve_context", lambda q: "Refunds take 5 days.")
    monkeypatch.setattr(twilio_server, "complete_json",
                        lambda *a, **k: {"answer": "Let me get a colleague.", "escalate": True})
    monkeypatch.setattr(twilio_server, "ESCALATION_NUMBER", "+15551112222")
    params = {"CallSid": "CA9", "SpeechResult": "my refund is broken again"}
    r = voice.post("/voice-respond", data=params, headers=signed("/voice-respond", params))
    assert r.status_code == 200 and b"<Dial>" in r.data and b"+15551112222" in r.data


def test_normal_answer_does_not_escalate(voice, monkeypatch):
    monkeypatch.setattr(twilio_server, "retrieve_context", lambda q: "")
    # The answer text mentions "human agent" but escalate is false → no transfer.
    monkeypatch.setattr(twilio_server, "complete_json",
                        lambda *a, **k: {"answer": "Our human agent hours are 9 to 5.", "escalate": False})
    params = {"CallSid": "CA10", "SpeechResult": "what are your opening hours"}
    r = voice.post("/voice-respond", data=params, headers=signed("/voice-respond", params))
    assert b"<Dial>" not in r.data and b"<Gather" in r.data


def test_caller_keyword_escalates_without_llm(voice, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("LLM should not be called")
    monkeypatch.setattr(twilio_server, "complete_json", boom)
    params = {"CallSid": "CA11", "SpeechResult": "let me speak to a human please"}
    r = voice.post("/voice-respond", data=params, headers=signed("/voice-respond", params))
    assert r.status_code == 200 and (b"<Dial>" in r.data or b"<Hangup" in r.data)


def test_llm_failure_escalates(voice, monkeypatch):
    from llm_gateway import LLMError
    monkeypatch.setattr(twilio_server, "retrieve_context", lambda q: "")

    def fail(*a, **k):
        raise LLMError("provider down")
    monkeypatch.setattr(twilio_server, "complete_json", fail)
    reply = twilio_server.get_reply([], "hello", "")
    assert reply["escalate"] is True


# ── /make-call ────────────────────────────────────────────────────────────────

@pytest.fixture
def fake_twilio(monkeypatch):
    calls = []

    class Calls:
        def create(self, **kw):
            calls.append(kw)
            return SimpleNamespace(sid="CAfake")
    monkeypatch.setattr(twilio_server, "get_twilio_client", lambda: SimpleNamespace(calls=Calls()))
    return calls


ADMIN = {"Authorization": "Bearer voice-admin-secret"}


def test_make_call_requires_admin_token(voice, fake_twilio):
    body = {"phone_number": "+15551234567"}
    assert voice.post("/make-call", json=body).status_code == 401
    assert voice.post("/make-call", json=body, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert fake_twilio == []


def test_make_call_allowlist_and_rate_limit(voice, fake_twilio):
    assert voice.post("/make-call", json={"phone_number": "+447700900123"}, headers=ADMIN).status_code == 403
    ok = voice.post("/make-call", json={"phone_number": "+15551234567"}, headers=ADMIN)
    assert ok.status_code == 200 and ok.json["call_sid"] == "CAfake"
    assert fake_twilio[0]["to"] == "+15551234567"
    assert voice.post("/make-call", json={"phone_number": "+15551234567"}, headers=ADMIN).status_code == 200
    # CALL_RATE_LIMIT_PER_HOUR=2 in tests
    assert voice.post("/make-call", json={"phone_number": "+15551234567"}, headers=ADMIN).status_code == 429


def test_no_wildcard_cors_and_debug_off():
    assert twilio_server.VOICE_DEBUG is False
    client = twilio_server.app.test_client()
    r = client.get("/")
    assert "Access-Control-Allow-Origin" not in r.headers
