"""Retry/backoff/DLQ routing decisions (pure logic, no broker)."""

from __future__ import annotations

import json
import uuid

import pytest

from app.service.queue import DEAD_QUEUE, IngestJob, retry_delays, retry_queue_name, route_failure
from app.service.settings import ServiceSettings


def _settings(**kw) -> ServiceSettings:
    return ServiceSettings(**{"ingest_max_attempts": 5, "retry_base_delay_ms": 1000,
                              "retry_max_delay_ms": 60000, **kw})


def test_backoff_doubles_each_attempt():
    assert retry_delays(_settings()) == [1000, 2000, 4000, 8000]


def test_backoff_is_capped():
    assert retry_delays(_settings(ingest_max_attempts=9, retry_max_delay_ms=30000))[-3:] == [30000] * 3


def test_transient_failure_retries_with_next_delay():
    route = route_failure(2, _settings())
    assert route.kind == "retry"
    assert route.delay_ms == 2000
    assert route.next_attempt == 3
    assert route.queue == retry_queue_name(2000)


def test_last_attempt_goes_to_dead_letter_queue():
    route = route_failure(5, _settings())
    assert route.kind == "dead" and route.queue == DEAD_QUEUE


def test_permanent_failure_skips_retries():
    assert route_failure(1, _settings(), permanent=True).kind == "dead"


def test_single_attempt_config_never_retries():
    assert retry_delays(_settings(ingest_max_attempts=1)) == []
    assert route_failure(1, _settings(ingest_max_attempts=1)).kind == "dead"


def test_job_round_trips_and_has_stable_message_id():
    job = IngestJob(str(uuid.uuid4()), str(uuid.uuid4()), "a" * 64)
    assert IngestJob.from_body(job.to_body()) == job
    assert job.message_id == f"{job.document_id}:{job.content_hash}"


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        json.dumps({"tenant_id": "x", "document_id": str(uuid.uuid4()), "content_hash": "a" * 64}).encode(),
        json.dumps({"tenant_id": str(uuid.uuid4()), "document_id": str(uuid.uuid4()), "content_hash": "short"}).encode(),
        json.dumps({"tenant_id": str(uuid.uuid4())}).encode(),
    ],
)
def test_malformed_jobs_are_rejected(body):
    with pytest.raises((ValueError, KeyError)):
        IngestJob.from_body(body)
