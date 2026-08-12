"""Demo entrypoint for the sample auth app."""

from auth import authenticate, hash_password
from users import UserStore


def main() -> None:
    store = UserStore()
    store.add_user("alice", hash_password("secret"))
    ok = authenticate(store, "alice", "secret")
    print("login_ok" if ok else "login_failed")


if __name__ == "__main__":
    main()
