"""Tenant isolation: through the API routes AND through the agent tools."""

import io

import pytest

import llm_service
import rag_service

ALICE_SECRET = "Alice's launch codename is PERIWINKLE-ORCHID and ships in March."
BOB_SECRET   = "Bob's launch codename is TANGERINE-FALCON and ships in July."


@pytest.fixture
def echo_llm(monkeypatch):
    """The 'LLM' returns the prompt it was given, so we can see the retrieved context."""
    monkeypatch.setattr(llm_service, "complete", lambda prompt, **kw: prompt)


def upload_text(client, headers, name, text):
    r = client.post("/upload/", headers=headers,
                    files=[("files", (name, io.BytesIO(text.encode()), "text/plain"))])
    assert r.status_code == 200, r.text
    assert r.json()["success"], r.json()
    return r.json()["upload_ids"][0]


@pytest.fixture
def seeded(api_client, two_users):
    alice, bob = two_users
    a_id = upload_text(api_client, alice, "alice.txt", ALICE_SECRET)
    b_id = upload_text(api_client, bob, "bob.txt", BOB_SECRET)
    # BackgroundTasks run before TestClient returns, so both are indexed now.
    assert api_client.get(f"/upload-status/{a_id}", headers=alice).json()["stage"] == "indexed"
    return alice, bob, a_id, b_id


def test_data_routes_require_a_token(api_client):
    for method, path in [("get", "/db-files/"), ("post", "/query/"), ("post", "/query-agent/"),
                         ("post", "/reset/"), ("delete", "/files/x"), ("get", "/upload-status/x"),
                         ("get", "/sessions/s/logs"), ("get", "/auth/me"), ("post", "/website/")]:
        r = getattr(api_client, method)(path)
        assert r.status_code == 401, (method, path, r.status_code)


def test_forged_or_garbage_token_rejected(api_client):
    import jwt
    forged = jwt.encode({"sub": "someone", "exp": 9999999999}, "wrong-secret", algorithm="HS256")
    for tok in (forged, "garbage"):
        r = api_client.get("/db-files/", headers={"Authorization": f"Bearer {tok}"})
        assert r.status_code == 401


def test_query_only_sees_own_documents(api_client, seeded, echo_llm):
    alice, bob, *_ = seeded
    body = {"query": "What is the launch codename?", "content_types": ["text"]}
    a = api_client.post("/query/", headers=alice, json=body).json()["answer"]
    b = api_client.post("/query/", headers=bob, json=body).json()["answer"]
    assert "PERIWINKLE" in a and "TANGERINE" not in a
    assert "TANGERINE" in b and "PERIWINKLE" not in b


def test_client_cannot_choose_namespace_or_tenant(api_client, seeded, echo_llm):
    alice, bob, *_ = seeded
    me_bob = api_client.get("/auth/me", headers=bob).json()
    body = {"query": "launch codename", "namespace": f"u_{me_bob['user_id']}",
            "tenant_id": f"u_{me_bob['user_id']}", "user_id": me_bob["user_id"]}
    a = api_client.post("/query/", headers=alice, json=body).json()["answer"]
    assert "TANGERINE" not in a


def test_listing_is_scoped(api_client, seeded):
    alice, bob, a_id, b_id = seeded
    a_files = api_client.get("/db-files/", headers=alice).json()["files"]
    assert [f["file_id"] for f in a_files] == [a_id]
    assert api_client.get(f"/upload-status/{b_id}", headers=alice).status_code == 404


def test_cannot_delete_other_tenants_file(api_client, seeded):
    alice, bob, a_id, b_id = seeded
    assert api_client.delete(f"/files/{b_id}", headers=alice).status_code == 404
    assert api_client.get("/db-files/", headers=bob).json()["total"] == 1
    me_bob = api_client.get("/auth/me", headers=bob).json()
    assert rag_service.count_chunks(f"u_{me_bob['user_id']}") >= 1
    # owner can delete
    assert api_client.delete(f"/files/{b_id}", headers=bob).status_code == 200
    assert api_client.get("/db-files/", headers=bob).json()["total"] == 0
    assert rag_service.count_chunks(f"u_{me_bob['user_id']}") == 0


def test_reset_only_deletes_callers_data(api_client, seeded):
    alice, bob, *_ = seeded
    r = api_client.post("/reset/", headers=alice)
    assert r.status_code == 200
    assert api_client.get("/db-files/", headers=alice).json()["total"] == 0
    assert api_client.get("/db-files/", headers=bob).json()["total"] == 1


def test_agent_tools_are_bound_to_one_tenant(api_client, seeded):
    alice, bob, *_ = seeded
    me_alice = api_client.get("/auth/me", headers=alice).json()
    tools = {t.name: t for t in rag_service.build_agent_tools(
        tenant_id=f"u_{me_alice['user_id']}", content_types=["text"], top_k=5,
        use_reranker=False, use_query_rewriter=False)}

    found = tools["search_documents"].invoke({"query": "TANGERINE-FALCON launch codename July"})
    assert "PERIWINKLE" in found and "TANGERINE" not in found
    listing = tools["count_and_list_files"].invoke({"content_type": ""})
    assert "alice.txt" in listing and "bob.txt" not in listing
    assert "text content" in tools["list_indexed_content"].invoke({"dummy_input": ""})
    for name in ("search_images", "search_audio", "search_video"):
        assert "TANGERINE" not in tools[name].invoke({"query": "TANGERINE"})


def test_vector_store_refuses_operations_without_tenant():
    with pytest.raises(ValueError):
        rag_service.search("", "anything")
    with pytest.raises(ValueError):
        rag_service.delete_tenant_vectors("")
    with pytest.raises(ValueError):
        rag_service.build_agent_tools("", ["text"], 5, False, False)
