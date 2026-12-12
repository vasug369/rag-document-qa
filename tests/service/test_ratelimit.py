"""Token-bucket rate limiting in Redis."""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest

from app.service.ratelimit import RateLimiter

pytestmark = pytest.mark.anyio


@pytest.fixture
async def redis():
    url = os.environ.get("TEST_REDIS_URL")
    if not url:
        pytest.skip("TEST_REDIS_URL not set")
    from redis.asyncio import Redis

    client = Redis.from_url(url)
    try:
        await client.ping()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"redis unreachable: {exc}")
    yield client
    await client.aclose()


async def test_burst_is_allowed_then_limited(redis):
    limiter = RateLimiter(redis, burst_seconds=10, prefix=f"t-{uuid.uuid4().hex}")
    tenant = "tenant-1"
    # 60/min with a 10 s burst = a bucket of 10
    decisions = [await limiter.hit(tenant, 60) for _ in range(11)]

    assert all(d.allowed for d in decisions[:10])
    assert not decisions[10].allowed
    assert decisions[10].retry_after_s >= 1


async def test_tenants_have_independent_buckets(redis):
    limiter = RateLimiter(redis, burst_seconds=1, prefix=f"t-{uuid.uuid4().hex}")
    assert (await limiter.hit("a", 60)).allowed
    assert not (await limiter.hit("a", 60)).allowed
    assert (await limiter.hit("b", 60)).allowed


async def test_concurrent_requests_cannot_overspend(redis):
    """The Lua script is atomic: 50 simultaneous hits on a bucket of 5 admit 5."""
    limiter = RateLimiter(redis, burst_seconds=5, prefix=f"t-{uuid.uuid4().hex}")
    results = await asyncio.gather(*(limiter.hit("t", 60) for _ in range(50)))
    assert sum(r.allowed for r in results) == 5


async def test_bucket_refills_over_time(redis):
    limiter = RateLimiter(redis, burst_seconds=1, prefix=f"t-{uuid.uuid4().hex}")
    # 600/min = 10 tokens/s, bucket of 10
    for _ in range(10):
        await limiter.hit("t", 600)
    assert not (await limiter.hit("t", 600)).allowed
    await asyncio.sleep(0.25)
    assert (await limiter.hit("t", 600)).allowed
