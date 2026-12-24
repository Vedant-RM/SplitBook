# This file provides password hashing, signed authentication tokens, and inactive-account cleanup.
# It uses only Python's standard library so user authentication works without extra dependencies,
# keeping passwords salted/hashed and tokens tamper-evident with HMAC-SHA256.

# Import standard library cryptography, encoding, serialization, environment, and time utilities.
import base64
import hashlib
import hmac
import json
import os
import secrets
import time

# Read the token signing secret from the environment so production can override the dev fallback.
SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-change-me")
TOKEN_TTL_SECONDS = 7 * 24 * 60 * 60
PBKDF2_ITERATIONS = 100_000


# Encodes bytes as URL-safe base64 without trailing "=" padding so tokens stay clean in headers/URLs.
def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


# Restores any stripped "=" padding before decoding a URL-safe base64 segment.
def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


# Computes the base64url-encoded HMAC-SHA256 signature for an encoded token payload.
def _sign(payload_b64: str) -> str:
    digest = hmac.new(
        SECRET_KEY.encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return _b64url_encode(digest)


# Hashes a plaintext password using PBKDF2-HMAC-SHA256 with a fresh 16-byte random salt.
# Storing salt_hex:hash_hex ensures identical passwords produce different hashes and resists rainbow tables.
def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return f"{salt.hex()}:{derived.hex()}"


# Verifies a candidate password against a stored salt_hex:hash_hex value.
# hmac.compare_digest performs a constant-time comparison to prevent timing side-channel attacks.
def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, expected_hash_hex = stored_hash.split(":", 1)
        salt = bytes.fromhex(salt_hex)
    except (AttributeError, ValueError):
        return False

    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return hmac.compare_digest(derived.hex(), expected_hash_hex)


# Creates a stateless HMAC-SHA256 signed token formatted as "<payload_b64>.<sig_b64>".
# The payload holds user_id and an expiration timestamp 7 days in the future so tokens expire automatically.
def create_token(user_id: int) -> str:
    payload = {
        "user_id": user_id,
        "exp": int(time.time()) + TOKEN_TTL_SECONDS,
    }
    payload_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    signature = _sign(payload_b64)
    return f"{payload_b64}.{signature}"


# Validates a signed token's structure, HMAC signature, and expiration time.
# Returns the embedded user_id when valid, or None if the token was tampered with, malformed, or expired.
def verify_token(token: str) -> int | None:
    if not isinstance(token, str):
        return None

    parts = token.split(".")
    if len(parts) != 2:
        return None

    payload_b64, received_sig = parts
    expected_sig = _sign(payload_b64)
    if not hmac.compare_digest(received_sig, expected_sig):
        return None

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        user_id = payload["user_id"]
        exp = payload["exp"]
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        return None

    if isinstance(user_id, bool) or not isinstance(user_id, int):
        return None
    if isinstance(exp, bool) or not isinstance(exp, (int, float)):
        return None
    if time.time() >= exp:
        return None

    return user_id


# Removes user accounts that have been inactive for more than 365 days and commits the change.
# SQLite's datetime('now', '-365 days') matches the UTC format written by CURRENT_TIMESTAMP.
def cleanup_inactive_users(conn):
    conn.execute("DELETE FROM users WHERE last_active_at < datetime('now', '-365 days')")
    conn.commit()
