"""
twilio_server.py  —  Vexigent Call Support Server (OPTIONAL add-on)
Built by Ahmed Aslam
=====================================================
Flow per caller turn:
  Twilio STT → Flask → same hybrid retrieval as the web app (support tenant)
  → LLM gateway (structured {answer, escalate}) → TwiML TTS

The core platform runs without any of this; only start it if you want phone
support. It reuses backend/ modules, so point it at the same Qdrant server
(QDRANT_URL) as the API — embedded Qdrant cannot be shared between processes.

Required in .env:
    TWILIO_ACCOUNT_SID
    TWILIO_AUTH_TOKEN       also used to validate X-Twilio-Signature
    TWILIO_PHONE_NUMBER
    PUBLIC_URL              your public https URL (no trailing slash)
    VOICE_ADMIN_TOKEN       bearer token required by /make-call
    + the one LLM key for LLM_MODEL

Optional:
    SUPPORT_TENANT_ID       tenant whose documents answer calls (default: support)
    ESCALATION_NUMBER       E.164 number for human handoff
    MAX_TURNS               default: 20
    CALL_ALLOWED_PREFIXES   comma list of E.164 prefixes /make-call may dial (e.g. +91,+44)
    CALL_RATE_LIMIT_PER_HOUR  default: 5 (per destination number and global x4)
    DEFAULT_COUNTRY_CODE    prefix for numbers without "+" (default: +91)
    VOICE_DEBUG             default: false
"""

import functools
import hmac
import logging
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request
from twilio.request_validator import RequestValidator
from twilio.twiml.voice_response import Dial, Gather, VoiceResponse

load_dotenv()

# Reuse the backend's retrieval + gateway (one key, one vector store).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from llm_gateway import LLMError, complete_json  # noqa: E402
from rag_service import retrieve  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("voice")

app = Flask(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
TWILIO_ACCOUNT_SID  = os.environ.get("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN   = os.environ.get("TWILIO_AUTH_TOKEN", "")
TWILIO_PHONE_NUMBER = os.environ.get("TWILIO_PHONE_NUMBER", "")
PUBLIC_URL          = os.environ.get("PUBLIC_URL", "").rstrip("/")
ESCALATION_NUMBER   = os.environ.get("ESCALATION_NUMBER", "")
MAX_TURNS           = int(os.environ.get("MAX_TURNS", "20"))
SUPPORT_TENANT_ID   = os.environ.get("SUPPORT_TENANT_ID", "support")
VOICE_ADMIN_TOKEN   = os.environ.get("VOICE_ADMIN_TOKEN", "")
CALL_ALLOWED_PREFIXES = [p.strip() for p in os.environ.get("CALL_ALLOWED_PREFIXES", "").split(",") if p.strip()]
CALL_RATE_LIMIT_PER_HOUR = int(os.environ.get("CALL_RATE_LIMIT_PER_HOUR", "5"))
DEFAULT_COUNTRY_CODE = os.environ.get("DEFAULT_COUNTRY_CODE", "+91")
VOICE_DEBUG         = os.environ.get("VOICE_DEBUG", "false").strip().lower() in ("1", "true", "yes")

# ── Voice settings ────────────────────────────────────────────────────────────
# Polly.Joanna       = US female (original — feeble on phone)
# Polly.Matthew      = US male, deeper and clearer on phone calls
# Polly.Joanna-Neural = Neural version, much more natural (requires Twilio add-on)
# Polly.Raveena      = Indian-English female
VOICE = "Polly.Matthew"


# SSML prosody: rate="slow" gives user more time to process,
# volume="+6dB" makes voice noticeably louder on phone.
def ssml(text: str) -> str:
    """Wrap reply text in SSML prosody for clearer, slower, louder speech."""
    # Escape any special XML characters in the text
    safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (
        '<speak>'
        '<prosody rate="slow" volume="+6dB">'
        f'{safe}'
        '</prosody>'
        '</speak>'
    )


# ── Gather settings ───────────────────────────────────────────────────────────
# speech_timeout = seconds of silence AFTER speech ends before Twilio submits.
#   "auto" is too aggressive (cuts off mid-sentence). Use 3 seconds.
# timeout        = seconds to wait for speech to START before Gather fires.
#   Default is 5s — increase to 8s so users have time to think.
# action_on_empty_result = "true" stops Twilio submitting empty results immediately.
GATHER_KWARGS = dict(
    input="speech",
    method="POST",
    speech_timeout="3",          # wait 3s of silence after speech ends
    timeout=8,                   # wait 8s for speech to start
    action_on_empty_result="true",  # don't fire immediately on silence
    language="en-US",
    speech_model="phone_call",   # optimised STT model for phone audio quality
)

_twilio_client = None


def get_twilio_client():
    global _twilio_client
    if _twilio_client is None:
        from twilio.rest import Client
        _twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
    return _twilio_client


# call_sid → {"history": [...], "turns": int, "silence": int, "unresolved": int}
call_sessions: dict = {}


# ── Security: Twilio signature + admin token + rate limit ─────────────────────

def _public_request_url() -> str:
    """URL Twilio signed: the public URL, not the proxied internal one."""
    if PUBLIC_URL:
        qs = request.query_string.decode()
        return f"{PUBLIC_URL}{request.path}" + (f"?{qs}" if qs else "")
    return request.url


def twilio_signed(view):
    """Reject webhook calls that are not signed by Twilio with our auth token."""
    @functools.wraps(view)
    def wrapper(*args, **kwargs):
        if not TWILIO_AUTH_TOKEN:
            logger.error("TWILIO_AUTH_TOKEN not set — rejecting webhook")
            return Response("Forbidden", status=403)
        validator = RequestValidator(TWILIO_AUTH_TOKEN)
        signature = request.headers.get("X-Twilio-Signature", "")
        if not validator.validate(_public_request_url(), request.form.to_dict(), signature):
            logger.warning("Invalid Twilio signature on %s", request.path)
            return Response("Forbidden", status=403)
        return view(*args, **kwargs)
    return wrapper


class RateLimiter:
    """Sliding one-hour window, in memory (single process)."""

    def __init__(self, per_key: int, global_limit: int):
        self.per_key, self.global_limit = per_key, global_limit
        self._hits: dict = {}
        self._all: deque = deque()
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.time()
        with self._lock:
            while self._all and now - self._all[0] > 3600:
                self._all.popleft()
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] > 3600:
                q.popleft()
            if len(q) >= self.per_key or len(self._all) >= self.global_limit:
                return False
            q.append(now)
            self._all.append(now)
            return True


call_limiter = RateLimiter(CALL_RATE_LIMIT_PER_HOUR, CALL_RATE_LIMIT_PER_HOUR * 4)


def _admin_token_ok() -> bool:
    header = request.headers.get("Authorization", "")
    token = header[7:] if header.lower().startswith("bearer ") else ""
    return bool(VOICE_ADMIN_TOKEN) and hmac.compare_digest(token, VOICE_ADMIN_TOKEN)


# ── RAG: retrieve context from the support tenant ─────────────────────────────

def retrieve_context(question: str, top_k: int = 4) -> str:
    try:
        docs = retrieve(question, tenant_id=SUPPORT_TENANT_ID, content_types=["text"], top_k=top_k)
        return "\n\n".join(d.page_content for d in docs)
    except Exception as e:
        logger.error("Retrieval error: %s", e)
        return ""


# ── LLM: structured reply through the gateway ─────────────────────────────────

SYSTEM_PROMPT = """
You are an AI phone support agent for Vexigent, an AI document-query platform built by Ahmed Aslam.
If anyone asks who built or created Vexigent, say: "Vexigent was built by Ahmed Aslam."

THIS IS A VOICE PHONE CALL — rules you must follow:
- Reply in 1 to 2 sentences only. Maximum 40 words.
- Never use bullet points, lists, markdown, asterisks, or any symbols.
- Speak naturally and warmly, like a friendly support agent on the phone.
- Do not say "According to the documentation" or "Based on the context".
- Answer only from the context provided in the message.
- If the answer is not in the context, say you don't have that detail right now.

Respond ONLY with a JSON object: {"answer": "<what to say>", "escalate": <true|false>}
Set "escalate" to true when the caller asks for a person, is clearly frustrated,
or the issue cannot be resolved from the context.
""".strip()

HUMAN_KEYWORDS = ("agent", "human", "representative", "real person", "operator", "speak to someone")
FALLBACK_REPLY = "I'm having a small technical issue. Let me connect you to our team."


def caller_wants_human(speech: str) -> bool:
    lowered = speech.lower()
    return any(k in lowered for k in HUMAN_KEYWORDS)


def get_reply(history: list, question: str, context: str) -> dict:
    """Return {"answer": str, "escalate": bool}. Provider failure → escalate."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history[-6:])   # last 3 exchanges for memory
    user_content = (
        f"Context from documentation:\n{context}\n\nCaller said: {question}"
        if context else
        f"Caller said: {question}"
    )
    messages.append({"role": "user", "content": user_content})
    try:
        data = complete_json(messages, max_tokens=150, temperature=0.2)
        answer = str(data.get("answer", "")).strip()
        if not answer:
            raise LLMError("empty answer")
        return {"answer": answer, "escalate": bool(data.get("escalate", False))}
    except LLMError as e:
        logger.error("LLM error: %s", e)
        return {"answer": FALLBACK_REPLY, "escalate": True}


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "status": "running",
        "platform": "Vexigent Call Support",
        "built_by": "Ahmed Aslam",
        "support_tenant": SUPPORT_TENANT_ID,
        "public_url_configured": bool(PUBLIC_URL),
        "escalation_configured": bool(ESCALATION_NUMBER),
    })


@app.route("/make-call", methods=["POST"])
def make_call():
    if not _admin_token_ok():
        return jsonify({"error": "unauthorized"}), 401
    data      = request.get_json(silent=True) or {}
    to_number = str(data.get("phone_number", "")).strip()
    if not to_number:
        return jsonify({"error": "phone_number is required"}), 400
    digits = "".join(filter(str.isdigit, to_number))
    to_number = ("+" + digits) if to_number.startswith("+") else (DEFAULT_COUNTRY_CODE + digits)
    if not 8 <= len(digits) <= 15:
        return jsonify({"error": "invalid phone number"}), 400
    if CALL_ALLOWED_PREFIXES and not any(to_number.startswith(p) for p in CALL_ALLOWED_PREFIXES):
        return jsonify({"error": "destination not allowed"}), 403
    if not call_limiter.allow(to_number):
        return jsonify({"error": "rate limit exceeded, try again later"}), 429
    if not PUBLIC_URL:
        return jsonify({"error": "PUBLIC_URL env var is not set"}), 500
    try:
        call = get_twilio_client().calls.create(
            to=to_number,
            from_=TWILIO_PHONE_NUMBER,
            url=f"{PUBLIC_URL}/voice-welcome",
        )
        logger.info("make-call %s → %s***", call.sid, to_number[:4])
        return jsonify({"success": True, "call_sid": call.sid})
    except Exception as e:
        logger.error("make-call failed: %s", e)
        return jsonify({"error": "call could not be placed"}), 502


@app.route("/voice-welcome", methods=["POST"])
@twilio_signed
def voice_welcome():
    call_sid = request.form.get("CallSid", "unknown")
    call_sessions[call_sid] = {"history": [], "turns": 0, "silence": 0}
    logger.info("welcome call=%s", call_sid)

    resp   = VoiceResponse()
    gather = Gather(action=f"{PUBLIC_URL}/voice-respond", **GATHER_KWARGS)
    gather.say(
        ssml("Hello! Welcome to Vexigent support. How can I help you today?"),
        voice=VOICE,
    )
    resp.append(gather)
    resp.redirect(f"{PUBLIC_URL}/voice-silence")
    return Response(str(resp), mimetype="text/xml")


@app.route("/voice-respond", methods=["POST"])
@twilio_signed
def voice_respond():
    call_sid = request.form.get("CallSid", "unknown")
    speech   = request.form.get("SpeechResult", "").strip()

    session = call_sessions.setdefault(call_sid, {"history": [], "turns": 0, "silence": 0})

    if not speech:
        return _silence(call_sid)

    session["silence"] = 0
    session["turns"]  += 1
    logger.info("respond call=%s turn=%d", call_sid, session["turns"])

    if session["turns"] > MAX_TURNS:
        return _goodbye("We've had a great conversation. Thank you for calling Vexigent. Goodbye!")

    if caller_wants_human(speech):
        return _escalate("Sure, let me connect you to a member of our team.")

    context = retrieve_context(speech)
    reply   = get_reply(session["history"], speech, context)

    session["history"].append({"role": "user",      "content": speech})
    session["history"].append({"role": "assistant", "content": reply["answer"]})

    if reply["escalate"]:
        return _escalate(reply["answer"])

    resp   = VoiceResponse()
    gather = Gather(action=f"{PUBLIC_URL}/voice-respond", **GATHER_KWARGS)
    gather.say(ssml(reply["answer"]), voice=VOICE)
    resp.append(gather)
    resp.redirect(f"{PUBLIC_URL}/voice-silence")
    return Response(str(resp), mimetype="text/xml")


@app.route("/voice-silence", methods=["POST"])
@twilio_signed
def voice_silence():
    call_sid = request.form.get("CallSid", "unknown")
    return _silence(call_sid)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _silence(call_sid: str) -> Response:
    session = call_sessions.setdefault(call_sid, {"history": [], "turns": 0, "silence": 0})
    session["silence"] += 1
    if session["silence"] >= 2:
        call_sessions.pop(call_sid, None)
        return _goodbye("I haven't heard anything. Thank you for calling Vexigent. Goodbye!")
    resp   = VoiceResponse()
    gather = Gather(action=f"{PUBLIC_URL}/voice-respond", **GATHER_KWARGS)
    gather.say(ssml("Sorry, I didn't catch that. Could you please repeat your question?"), voice=VOICE)
    resp.append(gather)
    resp.redirect(f"{PUBLIC_URL}/voice-silence")
    return Response(str(resp), mimetype="text/xml")


def _goodbye(message: str) -> Response:
    resp = VoiceResponse()
    resp.say(ssml(message), voice=VOICE)
    resp.hangup()
    return Response(str(resp), mimetype="text/xml")


def _escalate(ai_message: str) -> Response:
    resp = VoiceResponse()
    resp.say(ssml(ai_message), voice=VOICE)
    if ESCALATION_NUMBER:
        resp.say(ssml("Connecting you now. Please hold for a moment."), voice=VOICE)
        dial = Dial()
        dial.number(ESCALATION_NUMBER)
        resp.append(dial)
    else:
        resp.say(ssml(
            "Our agents are unavailable right now. "
            "Please call back during business hours. Goodbye!"
        ), voice=VOICE)
        resp.hangup()
    return Response(str(resp), mimetype="text/xml")


# ── Entry ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    missing = [k for k in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "PUBLIC_URL", "VOICE_ADMIN_TOKEN")
               if not os.environ.get(k)]
    if missing:
        logger.warning("Missing env vars for voice support: %s", ", ".join(missing))
    logger.info("Vexigent Call Support Server — tenant=%s, escalation=%s",
                SUPPORT_TENANT_ID, "on" if ESCALATION_NUMBER else "off")
    app.run(host=os.environ.get("VOICE_HOST", "127.0.0.1"),
            port=int(os.environ.get("VOICE_PORT", "5000")), debug=VOICE_DEBUG)
