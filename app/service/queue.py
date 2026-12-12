"""RabbitMQ topology and retry routing for document ingestion.

    upload ──► [ingest] ──job──► ingest.jobs ──► worker ──ok──► ack
                  ▲                                 │
                  │                           transient error
                  │                                 ▼
                  └──(TTL expires)── ingest.retry.<delay>ms   (2s, 4s, 8s, …)
                                                    │
                          permanent error or attempts exhausted
                                                    ▼
                                  [ingest.dlx] ──dead──► ingest.dead

Backoff uses one queue per delay, each with a fixed ``x-message-ttl`` that
dead-letters back into the main exchange. A single queue with per-message
expirations would not work: RabbitMQ only expires messages at the head of a
queue, so a 60 s retry would hold up a 2 s retry queued behind it.

Delivery is at-least-once. A worker that crashes after writing but before
acking will see the job again; idempotency lives in the worker (see
``worker.process_document``), not in the broker.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass

import aio_pika
from aio_pika.abc import AbstractChannel, AbstractExchange

from .settings import ServiceSettings

EXCHANGE = "ingest"
JOB_KEY = "job"
JOBS_QUEUE = "ingest.jobs"
DLX = "ingest.dlx"
DEAD_KEY = "dead"
DEAD_QUEUE = "ingest.dead"
ATTEMPT_HEADER = "x-attempt"


@dataclass(frozen=True)
class IngestJob:
    tenant_id: str
    document_id: str
    content_hash: str

    @property
    def message_id(self) -> str:
        # Same document + same bytes => same id, which makes duplicates easy to
        # spot in the management UI and in logs.
        return f"{self.document_id}:{self.content_hash}"

    def to_body(self) -> bytes:
        return json.dumps(asdict(self)).encode("utf-8")

    @classmethod
    def from_body(cls, body: bytes) -> "IngestJob":
        data = json.loads(body)
        job = cls(
            tenant_id=str(uuid.UUID(data["tenant_id"])),
            document_id=str(uuid.UUID(data["document_id"])),
            content_hash=str(data["content_hash"]),
        )
        if len(job.content_hash) != 64:
            raise ValueError("content_hash must be a hex SHA-256")
        return job


@dataclass(frozen=True)
class Route:
    """Where a failed delivery goes next."""

    kind: str  # "retry" | "dead"
    delay_ms: int = 0
    next_attempt: int = 0

    @property
    def queue(self) -> str:
        return retry_queue_name(self.delay_ms) if self.kind == "retry" else DEAD_QUEUE


def retry_delays(settings: ServiceSettings) -> list[int]:
    """Delay before attempt 2, 3, … — exponential, capped."""
    return [
        min(settings.retry_base_delay_ms * 2**i, settings.retry_max_delay_ms)
        for i in range(max(0, settings.ingest_max_attempts - 1))
    ]


def retry_queue_name(delay_ms: int) -> str:
    return f"ingest.retry.{delay_ms}ms"


def route_failure(attempt: int, settings: ServiceSettings, permanent: bool = False) -> Route:
    """Decide what happens after attempt number ``attempt`` (1-based) failed."""
    if permanent or attempt >= settings.ingest_max_attempts:
        return Route(kind="dead")
    delays = retry_delays(settings)
    return Route(kind="retry", delay_ms=delays[attempt - 1], next_attempt=attempt + 1)


async def declare_topology(channel: AbstractChannel, settings: ServiceSettings) -> AbstractExchange:
    exchange = await channel.declare_exchange(EXCHANGE, aio_pika.ExchangeType.DIRECT, durable=True)
    dlx = await channel.declare_exchange(DLX, aio_pika.ExchangeType.DIRECT, durable=True)

    jobs = await channel.declare_queue(
        JOBS_QUEUE,
        durable=True,
        # A message the worker cannot even parse is rejected and lands here.
        arguments={"x-dead-letter-exchange": DLX, "x-dead-letter-routing-key": DEAD_KEY},
    )
    await jobs.bind(exchange, routing_key=JOB_KEY)

    dead = await channel.declare_queue(DEAD_QUEUE, durable=True)
    await dead.bind(dlx, routing_key=DEAD_KEY)

    for delay in sorted(set(retry_delays(settings))):
        await channel.declare_queue(
            retry_queue_name(delay),
            durable=True,
            arguments={
                "x-message-ttl": delay,
                "x-dead-letter-exchange": EXCHANGE,
                "x-dead-letter-routing-key": JOB_KEY,
            },
        )
    return exchange


def job_message(job: IngestJob, attempt: int = 1, headers: dict | None = None) -> aio_pika.Message:
    return aio_pika.Message(
        body=job.to_body(),
        content_type="application/json",
        delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
        message_id=job.message_id,
        headers={ATTEMPT_HEADER: attempt, **(headers or {})},
    )


class RabbitPublisher:
    """Publishes new ingest jobs. Publisher confirms are on (aio-pika default),
    so ``publish`` returns only after the broker has accepted the message."""

    def __init__(self, exchange: AbstractExchange) -> None:
        self.exchange = exchange

    async def publish(self, job: IngestJob) -> None:
        await self.exchange.publish(job_message(job), routing_key=JOB_KEY)
