"""In-memory user storage for the mini repo."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class UserRecord:
    username: str
    password_hash: str


class UserStore:
    """Dict-backed store for demo users."""

    def __init__(self) -> None:
        self._users: dict[str, UserRecord] = {}

    def add_user(self, username: str, password_hash: str) -> None:
        """Insert or overwrite a user record."""
        self._users[username] = UserRecord(username=username, password_hash=password_hash)

    def get_user(self, username: str) -> UserRecord | None:
        """Fetch a user by username, or None if missing."""
        return self._users.get(username)

    def list_usernames(self) -> list[str]:
        """Return all usernames."""
        return sorted(self._users)
