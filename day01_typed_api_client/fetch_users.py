"""Day 01 - Typed client for a public JSON API.

Fetches users from JSONPlaceholder (https://jsonplaceholder.typicode.com),
parses the raw JSON into frozen dataclasses with explicit validation, and
turns every failure mode (network, HTTP status, bad JSON, wrong shape) into a
single typed exception hierarchy.

Run:
    uv run python day01_typed_api_client/fetch_users.py
    uv run python day01_typed_api_client/fetch_users.py --user-id 3
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Any, Self

import httpx

BASE_URL = "https://jsonplaceholder.typicode.com"
DEFAULT_TIMEOUT = httpx.Timeout(10.0, connect=5.0)


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class ApiError(Exception):
    """Base class for every error this client raises."""


class ApiConnectionError(ApiError):
    """The request never got a response (DNS, refused, timeout, ...)."""


class ApiStatusError(ApiError):
    """The server answered with a non-2xx status code."""

    def __init__(self, status_code: int, url: str, body: str) -> None:
        self.status_code = status_code
        self.url = url
        self.body = body
        super().__init__(f"HTTP {status_code} for {url}: {body[:200]!r}")


class ApiDecodeError(ApiError):
    """The response body was not valid JSON."""


class ApiSchemaError(ApiError):
    """The JSON was valid but did not match the expected shape."""


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def _require_dict(value: object, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ApiSchemaError(f"{path}: expected object, got {type(value).__name__}")
    return value


def _get_str(data: dict[str, Any], key: str, path: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise ApiSchemaError(f"{path}.{key}: expected str, got {type(value).__name__}")
    return value


def _get_int(data: dict[str, Any], key: str, path: str) -> int:
    value = data.get(key)
    # bool is a subclass of int - reject it explicitly.
    if not isinstance(value, int) or isinstance(value, bool):
        raise ApiSchemaError(f"{path}.{key}: expected int, got {type(value).__name__}")
    return value


def _get_float_from_str(data: dict[str, Any], key: str, path: str) -> float:
    """JSONPlaceholder encodes coordinates as strings, e.g. "-37.3159"."""
    raw = _get_str(data, key, path)
    try:
        return float(raw)
    except ValueError as exc:
        raise ApiSchemaError(f"{path}.{key}: {raw!r} is not a number") from exc


# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Geo:
    lat: float
    lng: float

    @classmethod
    def from_json(cls, value: object, path: str = "geo") -> Self:
        data = _require_dict(value, path)
        return cls(
            lat=_get_float_from_str(data, "lat", path),
            lng=_get_float_from_str(data, "lng", path),
        )


@dataclass(frozen=True, slots=True)
class Address:
    street: str
    suite: str
    city: str
    zipcode: str
    geo: Geo

    @classmethod
    def from_json(cls, value: object, path: str = "address") -> Self:
        data = _require_dict(value, path)
        return cls(
            street=_get_str(data, "street", path),
            suite=_get_str(data, "suite", path),
            city=_get_str(data, "city", path),
            zipcode=_get_str(data, "zipcode", path),
            geo=Geo.from_json(data.get("geo"), f"{path}.geo"),
        )


@dataclass(frozen=True, slots=True)
class Company:
    name: str
    catch_phrase: str
    bs: str

    @classmethod
    def from_json(cls, value: object, path: str = "company") -> Self:
        data = _require_dict(value, path)
        return cls(
            name=_get_str(data, "name", path),
            catch_phrase=_get_str(data, "catchPhrase", path),
            bs=_get_str(data, "bs", path),
        )


@dataclass(frozen=True, slots=True)
class User:
    id: int
    name: str
    username: str
    email: str
    phone: str
    website: str
    address: Address
    company: Company

    @classmethod
    def from_json(cls, value: object, path: str = "user") -> Self:
        data = _require_dict(value, path)
        return cls(
            id=_get_int(data, "id", path),
            name=_get_str(data, "name", path),
            username=_get_str(data, "username", path),
            email=_get_str(data, "email", path),
            phone=_get_str(data, "phone", path),
            website=_get_str(data, "website", path),
            address=Address.from_json(data.get("address"), f"{path}.address"),
            company=Company.from_json(data.get("company"), f"{path}.company"),
        )


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #
class JsonPlaceholderClient:
    def __init__(self, base_url: str = BASE_URL, timeout: httpx.Timeout = DEFAULT_TIMEOUT) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _get_json(self, path: str) -> object:
        try:
            response = self._client.get(path)
        except httpx.TimeoutException as exc:
            raise ApiConnectionError(f"Timed out requesting {path}") from exc
        except httpx.RequestError as exc:
            raise ApiConnectionError(f"Could not reach {exc.request.url}: {exc}") from exc

        if not response.is_success:
            raise ApiStatusError(response.status_code, str(response.url), response.text)

        try:
            payload: object = response.json()
        except ValueError as exc:
            raise ApiDecodeError(f"Response from {response.url} is not valid JSON") from exc
        return payload

    def list_users(self) -> list[User]:
        payload = self._get_json("/users")
        if not isinstance(payload, list):
            raise ApiSchemaError(f"users: expected array, got {type(payload).__name__}")
        return [User.from_json(item, f"users[{i}]") for i, item in enumerate(payload)]

    def get_user(self, user_id: int) -> User:
        return User.from_json(self._get_json(f"/users/{user_id}"))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _format_user(user: User) -> str:
    geo = user.address.geo
    return (
        f"#{user.id:<3} {user.name:<26} @{user.username:<18} {user.email:<28} "
        f"{user.address.city} ({geo.lat:.2f}, {geo.lng:.2f}) - {user.company.name}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch typed users from JSONPlaceholder.")
    parser.add_argument("--user-id", type=int, help="Fetch a single user instead of all.")
    parser.add_argument("--base-url", default=BASE_URL, help="Override the API base URL.")
    args = parser.parse_args(argv)

    try:
        with JsonPlaceholderClient(base_url=args.base_url) as client:
            if args.user_id is not None:
                users = [client.get_user(args.user_id)]
            else:
                users = client.list_users()
    except ApiStatusError as exc:
        print(f"[status error] {exc.status_code} from {exc.url}", file=sys.stderr)
        return 2
    except ApiError as exc:
        print(f"[{type(exc).__name__}] {exc}", file=sys.stderr)
        return 1

    for user in users:
        print(_format_user(user))
    print(f"\nParsed {len(users)} user(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
