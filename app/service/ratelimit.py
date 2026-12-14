"""Per-tenant rate limiting: a token bucket in Redis.

Why a token bucket rather than a fixed window: a fixed window lets a tenant
send twice its limit across a window boundary, and a sliding log costs a
sorted-set entry per request. A bucket is two fields per tenant, allows a
bounded burst, and refills smoothly.

The whole read-refill-take step runs as one Lua script, so concurrent API
replicas cannot both spend the last token. Time comes from Redis (``TIME``),
not the caller, so clock skew between ECS tasks does not matter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from redis.asyncio import Redis

_TOKEN_BUCKET = """
local key = KEYS[1]
local rate = tonumber(ARGV[1])       -- tokens per second
local capacity = tonumber(ARGV[2])
local cost = tonumber(ARGV[3])

local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000

local state = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(state[1])
local ts = tonumber(state[2])
if tokens == nil then
  tokens = capacity
  ts = now
end

tokens = math.min(capacity, tokens + math.max(0, now - ts) * rate)
local allowed = 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
end

redis.call('HSET', key, 'tokens', tokens, 'ts', now)
-- idle buckets expire once they would have refilled anyway
redis.call('EXPIRE', key, math.ceil(capacity / rate) + 1)

local retry_after = 0
if allowed == 0 then
  retry_after = (cost - tokens) / rate
end
return {allowed, tostring(tokens), tostring(retry_after)}
"""


@dataclass(frozen=True)
class RateDecision:
    allowed: bool
    remaining: int
    retry_after_s: int


class RateLimiter:
    def __init__(self, redis: Redis, burst_seconds: int = 10, prefix: str = "rl") -> None:
        self.redis = redis
        self.burst_seconds = burst_seconds
        self.prefix = prefix
        self._script = redis.register_script(_TOKEN_BUCKET)

    def capacity_for(self, per_minute: int) -> float:
        return max(1.0, per_minute / 60.0 * self.burst_seconds)

    async def hit(self, tenant_id: str, per_minute: int, cost: int = 1) -> RateDecision:
        rate = per_minute / 60.0
        capacity = self.capacity_for(per_minute)
        allowed, tokens, retry_after = await self._script(
            keys=[f"{self.prefix}:{tenant_id}"], args=[rate, capacity, cost]
        )
        return RateDecision(
            allowed=bool(int(allowed)),
            remaining=int(math.floor(float(tokens))),
            retry_after_s=int(math.ceil(float(retry_after))),
        )
