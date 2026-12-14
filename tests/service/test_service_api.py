"""HTTP layer: API-key auth, per-tenant scoping, upload dedupe, SSE, 429s."""

from __future__ import annotations

import os

import httpx
import pytest

from app.service.api import ServiceState, create_app
from app.service.queue import IngestJob
from app.service.retrieval import TenantRetriever
from app.service.worker import process_document

from .conftest import make_tenant

pytestmark = pytest.mark.anyio

DOC = b"Canary deployments soak for two hours before production.\n\nRollbacks use the deploy tool."


class FakePublisher:
    def __init__(self) -> None:
        self.jobs: list[IngestJob] = []

    async def publish(self, job: IngestJob) -> None:
        self.jobs.append(job)


@pytest.fixture
async def limiter():
    url = os.environ.get("TEST_REDIS_URL")
    if not url:
        yield None
        return
    import uuid

    from redis.asyncio import Redis

    from app.service.ratelimit import RateLimiter

    client = Redis.from_url(url)
    yield RateLimiter(client, burst_seconds=10, prefix=f"t-{uuid.uuid4().hex}")
    await client.aclose()


@pytest.fixture
async def service(pool, embedder, service_settings, limiter):
    publisher = FakePublisher()
    state = ServiceState(
        settings=service_settings,
        pool=pool,
        limiter=limiter,
        publisher=publisher,
        retriever=TenantRetriever(pool, embedder, service_settings),
    )
    app = create_app(state)
    app.state.svc = state
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client, state, publisher


def _auth(tenant) -> dict:
    return {"X-API-Key": tenant.key}


async def _upload(client, tenant, name="runbook.md", content=DOC):
    return await client.post("/v1/documents", headers=_auth(tenant), files=[("files", (name, content))])


@pytest.mark.parametrize(
    "headers",
    [{}, {"X-API-Key": "not-a-key"}, {"X-API-Key": "rdq_abcd1234_wrong"}, {"Authorization": "Bearer rdq_x_y"}],
)
async def test_requests_without_a_valid_key_are_rejected(service, headers):
    client, _, _ = service
    assert (await client.get("/v1/documents", headers=headers)).status_code == 401


async def test_bearer_header_is_accepted(service, tenant_a):
    client, _, _ = service
    response = await client.get("/v1/documents", headers={"Authorization": f"Bearer {tenant_a.key}"})
    assert response.status_code == 200


async def test_upload_queues_a_job_and_dedupes_identical_content(service, tenant_a):
    client, _, publisher = service
    first = await _upload(client, tenant_a)
    second = await _upload(client, tenant_a, name="copy-of-runbook.md")

    assert first.status_code == second.status_code == 202
    doc = first.json()["documents"][0]
    again = second.json()["documents"][0]
    assert doc["duplicate"] is False and again["duplicate"] is True
    assert again["id"] == doc["id"]
    assert len(publisher.jobs) == 1


async def test_same_content_from_two_tenants_is_two_documents(service, tenant_a, tenant_b):
    client, _, publisher = service
    a = (await _upload(client, tenant_a)).json()["documents"][0]
    b = (await _upload(client, tenant_b)).json()["documents"][0]
    assert a["id"] != b["id"] and not b["duplicate"]
    assert len(publisher.jobs) == 2


async def test_unsupported_files_are_rejected(service, tenant_a):
    client, _, _ = service
    response = await _upload(client, tenant_a, name="evil.exe", content=b"MZ")
    assert response.status_code == 400


async def test_other_tenants_documents_look_like_they_do_not_exist(service, tenant_a, tenant_b):
    client, _, _ = service
    doc_id = (await _upload(client, tenant_a)).json()["documents"][0]["id"]

    assert (await client.get(f"/v1/documents/{doc_id}", headers=_auth(tenant_a))).status_code == 200
    assert (await client.get(f"/v1/documents/{doc_id}", headers=_auth(tenant_b))).status_code == 404
    assert (await client.delete(f"/v1/documents/{doc_id}", headers=_auth(tenant_b))).status_code == 404
    assert (await client.get("/v1/documents", headers=_auth(tenant_b))).json()["documents"] == []
    assert (await client.get(f"/v1/documents/{doc_id}", headers=_auth(tenant_a))).status_code == 200


async def test_search_is_scoped_to_the_callers_tenant(service, embedder, tenant_a, tenant_b):
    client, state, publisher = service
    await _upload(client, tenant_a)
    for job in publisher.jobs:
        await process_document(state.pool, embedder, state.settings, job)

    hits = await client.post("/v1/search", headers=_auth(tenant_a), json={"question": "how long is the canary soak"})
    empty = await client.post("/v1/search", headers=_auth(tenant_b), json={"question": "how long is the canary soak"})

    assert hits.status_code == 200 and hits.json()["results"][0]["document"] == "runbook.md"
    assert empty.status_code == 409


async def test_stream_emits_sources_then_tokens_then_ttft(service, embedder, tenant_a, monkeypatch):
    client, state, publisher = service
    await _upload(client, tenant_a)
    await process_document(state.pool, embedder, state.settings, publisher.jobs[0])

    state.settings.gemini_api_key = "test-key"
    from app import generation

    monkeypatch.setattr(generation, "stream_answer", lambda *a, **k: iter(["Two ", "hours [1]."]))

    response = await client.post("/v1/ask/stream", headers=_auth(tenant_a), json={"question": "soak time?"})
    body = response.text

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "retrieval;dur=" in response.headers["server-timing"]
    assert body.index("event: sources") < body.index("event: token") < body.index("event: done")
    assert '"ttft_ms": ' in body and '"ttft_ms": null' not in body


async def test_stream_without_gemini_key_is_503(service, tenant_a):
    client, _, _ = service
    response = await client.post("/v1/ask/stream", headers=_auth(tenant_a), json={"question": "x"})
    assert response.status_code == 503


async def test_rate_limit_returns_429_with_retry_after(service, database):
    client, state, _ = service
    if state.limiter is None:
        pytest.skip("TEST_REDIS_URL not set")
    slow = make_tenant(database, rate_limit=6)  # 6/min, 10 s burst => bucket of 1
    assert (await client.get("/v1/documents", headers=_auth(slow))).status_code == 200
    limited = await client.get("/v1/documents", headers=_auth(slow))
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) >= 1
