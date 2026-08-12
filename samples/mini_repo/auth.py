"""Authentication helpers for the mini repo.

Validates username/password pairs against a user store.
"""

from __future__ import annotations

import hashlib

from .users import UserStore


def hash_password(password: str) -> str:
    """Return a SHA-256 hex digest for the given password."""
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def authenticate(store: UserStore, username: str, password: str) -> bool:
    """Return True when the password matches the stored hash for username."""
    record = store.get_user(username)
    if record is None:
        return False
    return record.password_hash == hash_password(password)
