"""LLM gateway: routing through LiteLLM (mocked) and error propagation."""

import io
from types import SimpleNamespace

import pytest

import llm_gateway
from llm_gateway import LLMError


def fake_response(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


@pytest.fixture
def captured(monkeypatch):
    calls = []

    def completion(**kw):
        calls.append(kw)
        return fake_response("hello from the model")
    monkeypatch.setattr(llm_gateway.litellm, "completion", completion)
    return calls


def test_complete_uses_configured_default_model(captured):
    assert llm_gateway.complete("hi") == "hello from the model"
    assert captured[0]["model"] == "openai/gpt-4o-mini"
    assert captured[0]["messages"] == [{"role": "user", "content": "hi"}]


def test_system_prompt_and_explicit_key(captured, monkeypatch):
    monkeypatch.setattr(llm_gateway, "LLM_API_KEY", "sk-one-key")
    llm_gateway.complete("q", system="be brief", model="anthropic/claude-sonnet-4-5")
    kw = captured[0]
    assert kw["model"] == "anthropic/claude-sonnet-4-5"
    assert kw["api_key"] == "sk-one-key"
    assert kw["messages"][0] == {"role": "system", "content": "be brief"}


def test_resolve_model_allowlist():
    assert llm_gateway.resolve_model("anthropic/claude-sonnet-4-5") == "anthropic/claude-sonnet-4-5"
    assert llm_gateway.resolve_model("openai/o1-pro-super-expensive") == "openai/gpt-4o-mini"
    assert llm_gateway.resolve_model(None) == "openai/gpt-4o-mini"


def test_provider_error_raises_llm_error(monkeypatch):
    def boom(**kw):
        raise RuntimeError("401 invalid api key")
    monkeypatch.setattr(llm_gateway.litellm, "completion", boom)
    with pytest.raises(LLMError, match="invalid api key"):
        llm_gateway.complete("hi")


def test_empty_response_is_an_error(monkeypatch):
    monkeypatch.setattr(llm_gateway.litellm, "completion", lambda **kw: fake_response("   "))
    with pytest.raises(LLMError):
        llm_gateway.complete("hi")


def test_complete_json_tolerates_fences(monkeypatch):
    monkeypatch.setattr(llm_gateway.litellm, "completion",
                        lambda **kw: fake_response('```json\n{"answer": "ok", "escalate": false}\n```'))
    assert llm_gateway.complete_json("x") == {"answer": "ok", "escalate": False}
    monkeypatch.setattr(llm_gateway.litellm, "completion", lambda **kw: fake_response("no json here"))
    with pytest.raises(LLMError):
        llm_gateway.complete_json("x")


def test_vision_goes_through_gateway(captured, tmp_path):
    img = tmp_path / "pic.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    llm_gateway.describe_image(str(img), "describe")
    content = captured[0]["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "describe"}
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert captured[0]["model"] == "openai/gpt-4o-mini"


def test_agent_chat_model_is_litellm():
    from langchain_litellm import ChatLiteLLM
    m = llm_gateway.get_chat_model("anthropic/claude-sonnet-4-5")
    assert isinstance(m, ChatLiteLLM) and m.model == "anthropic/claude-sonnet-4-5"


def test_query_route_returns_502_not_success_on_llm_error(api_client, two_users, monkeypatch):
    alice, _ = two_users
    api_client.post("/upload/", headers=alice, files=[("files", ("n.txt", io.BytesIO(b"some notes"), "text/plain"))])

    def boom(**kw):
        raise RuntimeError("upstream exploded")
    monkeypatch.setattr(llm_gateway.litellm, "completion", boom)
    r = api_client.post("/query/", headers=alice, json={"query": "notes?"})
    assert r.status_code == 502
    assert "upstream exploded" in r.json()["detail"]


def test_query_route_success_path(api_client, two_users, captured):
    alice, _ = two_users
    r = api_client.post("/query/", headers=alice, json={"query": "anything", "model_name": "anthropic/claude-sonnet-4-5"})
    assert r.status_code == 200 and r.json()["success"] is True
    assert r.json()["answer"] == "hello from the model"
    assert captured[-1]["model"] == "anthropic/claude-sonnet-4-5"


def test_agent_route_provider_error_is_502(api_client, two_users, monkeypatch):
    alice, _ = two_users

    def boom(**kw):
        raise RuntimeError("agent upstream down")
    monkeypatch.setattr(llm_gateway.litellm, "completion", boom)
    import litellm
    monkeypatch.setattr(litellm, "completion", boom)
    r = api_client.post("/query-agent/", headers=alice, json={"query": "list my files"})
    assert r.status_code == 502


def test_vision_failure_falls_back_to_metadata(monkeypatch, tmp_path):
    from PIL import Image
    import media_utils
    p = tmp_path / "x.png"
    Image.new("RGB", (8, 4)).save(p)
    monkeypatch.setattr(media_utils, "describe_image", lambda *a, **k: (_ for _ in ()).throw(LLMError("down")))
    out = media_utils.process_image(str(p))
    assert "8x4" in out


def test_frame_prompt_is_per_call_not_shared(monkeypatch, tmp_path):
    import media_utils
    prompts = []
    monkeypatch.setattr(media_utils, "describe_image", lambda path, prompt, **k: prompts.append(prompt) or "ok")
    svc = media_utils.image_captioning_service
    svc.generate_comprehensive_description("a.jpg", prompt_prefix="FRAME AT 30s. ")
    svc.generate_comprehensive_description("b.jpg")
    assert prompts[0].startswith("FRAME AT 30s.")
    assert prompts[1] == media_utils.VISION_PROMPT


def test_react_agent_runs_through_gateway_with_tenant_tools(api_client, two_users, monkeypatch):
    """Full ReAct loop with a scripted model: tool call → observation → final answer."""
    import litellm
    alice, bob = two_users
    api_client.post("/upload/", headers=alice, files=[("files", ("a.txt", io.BytesIO(b"alpha notes"), "text/plain"))])
    api_client.post("/upload/", headers=bob, files=[("files", ("b.txt", io.BytesIO(b"bravo notes"), "text/plain"))])

    script = iter([
        "Thought: list files\nAction: count_and_list_files\nAction Input: text",
        "Thought: I now have enough information to answer\nFinal Answer: You have one file.",
    ])
    calls = []

    def scripted(**kw):
        calls.append(kw)
        return litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": next(script)}}])
    monkeypatch.setattr(litellm, "completion", scripted)

    r = api_client.post("/query-agent/", headers=alice,
                        json={"query": "how many files do I have?", "model_name": "anthropic/claude-sonnet-4-5"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "You have one file."
    assert "count_and_list_files" in body["explanation"]
    assert "a.txt" in body["explanation"] and "b.txt" not in body["explanation"]
    assert all(c["model"] == "anthropic/claude-sonnet-4-5" for c in calls)


# ── Reasoning models (gpt-5/6, o-series) take effort + max_completion_tokens ──

def test_reasoning_model_detection():
    for m in ["openai/gpt-6-luna", "openrouter/openai/o3", "gpt-5-mini", "openai/O4-mini"]:
        assert llm_gateway.is_reasoning_model(m), m
    for m in ["openai/gpt-4o-mini", "anthropic/claude-sonnet-4-5", "ollama/llama3.1"]:
        assert not llm_gateway.is_reasoning_model(m), m


def test_reasoning_model_gets_effort_not_temperature(captured, monkeypatch):
    monkeypatch.setattr(llm_gateway, "LLM_REASONING_EFFORT", "none")
    llm_gateway.complete("q", model="openai/gpt-6-luna", max_tokens=150, temperature=0.2)
    kw = captured[0]
    assert kw["reasoning_effort"] == "none" and kw["max_completion_tokens"] == 150
    assert "temperature" not in kw and "max_tokens" not in kw


def test_classic_model_keeps_temperature(captured):
    llm_gateway.complete("q", model="openai/gpt-4o-mini", max_tokens=150, temperature=0.2)
    kw = captured[0]
    assert kw["temperature"] == 0.2 and kw["max_tokens"] == 150
    assert "reasoning_effort" not in kw


def test_chat_model_for_reasoning_model(monkeypatch):
    monkeypatch.setattr(llm_gateway, "LLM_REASONING_EFFORT", "low")
    m = llm_gateway.get_chat_model("openai/gpt-6-luna", max_tokens=900)
    assert m.model_kwargs == {"max_completion_tokens": 900, "reasoning_effort": "low"}
    assert m.temperature is None
