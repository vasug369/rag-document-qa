"""End-to-end through a real RabbitMQ: retries back off, then dead-letter."""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest

from app.service import worker as worker_module
from app.service.queue import ATTEMPT_HEADER, DEAD_QUEUE, JOBS_QUEUE, IngestJob, declare_topology, job_message, JOB_KEY, EXCHANGE
from app.service.settings import ServiceSettings

pytestmark = pytest.mark.anyio


@pytest.fixture
async def channel():
    url = os.environ.get("TEST_RABBITMQ_URL")
    if not url:
        pytest.skip("TEST_RABBITMQ_URL not set")
    import aio_pika

    try:
        connection = await aio_pika.connect_robust(url, timeout=3)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"rabbitmq unreachable: {exc}")
    ch = await connection.channel()
    yield ch
    await connection.close()


async def _drain(queue) -> list:
    messages = []
    while (message := await queue.get(no_ack=True, fail=False)) is not None:
        messages.append(message)
    return messages


async def _wait_for(queue, timeout=8.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        message = await queue.get(no_ack=True, fail=False)
        if message is not None:
            return message
        await asyncio.sleep(0.05)
    raise AssertionError("nothing arrived in the dead-letter queue")


async def test_failing_job_retries_with_backoff_then_dead_letters(channel, monkeypatch):
    settings = ServiceSettings(ingest_max_attempts=3, retry_base_delay_ms=50, retry_max_delay_ms=1000)
    attempts: list[tuple[int, float]] = []
    loop = asyncio.get_running_loop()

    async def always_fails(pool, embedder, s, job):
        attempts.append(loop.time())
        raise RuntimeError("embedding backend unavailable")

    async def no_db(*args, **kwargs):
        return None

    monkeypatch.setattr(worker_module, "process_document", always_fails)
    monkeypatch.setattr(worker_module, "record_failure", no_db)

    worker = worker_module.Worker(settings, pool=None, channel=channel, embedder=None)
    await worker.setup()
    jobs = await channel.get_queue(JOBS_QUEUE)
    dead = await channel.get_queue(DEAD_QUEUE)
    await _drain(jobs)
    await _drain(dead)

    tag = await jobs.consume(worker.handle)
    job = IngestJob(str(uuid.uuid4()), str(uuid.uuid4()), "c" * 64)
    exchange = await channel.get_exchange(EXCHANGE)
    await exchange.publish(job_message(job), routing_key=JOB_KEY)

    dead_letter = await _wait_for(dead)
    await jobs.cancel(tag)

    assert len(attempts) == 3
    gaps = [b - a for a, b in zip(attempts, attempts[1:])]
    assert gaps[0] >= 0.045 and gaps[1] >= 0.095, f"backoff not applied: {gaps}"
    assert dead_letter.headers[ATTEMPT_HEADER] == 3
    assert "embedding backend unavailable" in dead_letter.headers["x-error"]
    assert IngestJob.from_body(dead_letter.body) == job


async def test_unparseable_message_is_dead_lettered(channel):
    settings = ServiceSettings(ingest_max_attempts=3, retry_base_delay_ms=50, retry_max_delay_ms=1000)
    worker = worker_module.Worker(settings, pool=None, channel=channel, embedder=None)
    await worker.setup()
    jobs = await channel.get_queue(JOBS_QUEUE)
    dead = await channel.get_queue(DEAD_QUEUE)
    await _drain(jobs)
    await _drain(dead)

    import aio_pika

    tag = await jobs.consume(worker.handle)
    exchange = await channel.get_exchange(EXCHANGE)
    await exchange.publish(aio_pika.Message(body=b"{garbage"), routing_key=JOB_KEY)
    message = await _wait_for(dead)
    await jobs.cancel(tag)
    assert message.body == b"{garbage"
