"""Per-tenant API keys.

A key looks like ``rdq_<prefix>_<secret>``. The prefix is stored in clear so an
operator can tell keys apart and revoke one; only the SHA-256 of the whole key
is stored. SHA-256 (not bcrypt) is the right hash here: the key is 32 random
bytes, so there is nothing to brute-force, and the lookup sits on the hot path
of every request.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass

KEY_PREFIX = "rdq"


@dataclass(frozen=True)
class IssuedKey:
    plaintext: str
    prefix: str
    digest: bytes


def hash_key(key: str) -> bytes:
    return hashlib.sha256(key.encode("utf-8")).digest()


def generate_key() -> IssuedKey:
    prefix = secrets.token_hex(4)
    plaintext = f"{KEY_PREFIX}_{prefix}_{secrets.token_urlsafe(32)}"
    return IssuedKey(plaintext=plaintext, prefix=prefix, digest=hash_key(plaintext))


def looks_like_key(value: str) -> bool:
    parts = value.split("_", 2)
    return len(parts) == 3 and parts[0] == KEY_PREFIX and all(parts)
