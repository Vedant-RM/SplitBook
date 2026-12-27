# This file provides password hashing, signed authentication tokens, and inactive-account cleanup.
# It uses only Python's standard library so user authentication works without extra dependencies,
# keeping passwords salted/hashed and tokens tamper-evident with HMAC-SHA256.

# Import standard library cryptography, encoding, serialization, environment, path, and time utilities.
import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path


# Reads KEY=VALUE pairs from a local .env file using only the standard library so local secrets
# work without extra dependencies. setdefault ensures real environment variables take precedence.
def _load_local_env(env_path: Path) -> None:
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)


_load_local_env(Path(__file__).resolve().parent / ".env")

# Fail loudly at startup if SECRET_KEY is missing or shorter than 32 characters instead of using
# a hardcoded fallback: a known or weak signing key lets anyone forge valid auth tokens.
SECRET_KEY = os.getenv("SECRET_KEY")
if not SECRET_KEY or len(SECRET_KEY.strip()) < 32:
    raise RuntimeError(
        "SECRET_KEY environment variable must be set and at least 32 characters long."
    )

TOKEN_TTL_SECONDS = 7 * 24 * 60 * 60

# Bumped to 600_000 iterations (OWASP PBKDF2-HMAC-SHA256 guidance) to slow down offline brute-force
# attacks if password hashes leak. Legacy 2-part hashes still verify using LEGACY_PBKDF2_ITERATIONS
# so existing accounts keep working seamlessly without forcing immediate password resets.
PBKDF2_ITERATIONS = 600_000
LEGACY_PBKDF2_ITERATIONS = 100_000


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
# Storing iterations:salt_hex:hash_hex embeds the cost factor so future bumps stay backward-compatible
# and identical passwords always produce different hashes (resisting rainbow tables).
def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return f"{PBKDF2_ITERATIONS}:{salt.hex()}:{derived.hex()}"


# Verifies a candidate password against either the new 3-part format (iterations:salt_hex:hash_hex)
# or the legacy 2-part format (salt_hex:hash_hex, defaulting to 100_000 iterations) so existing
# accounts continue to work. hmac.compare_digest prevents timing side-channel attacks.
def verify_password(password: str, stored_hash: str) -> bool:
    try:
        parts = stored_hash.split(":")
        if len(parts) == 3:
            iter_str, salt_hex, expected_hash_hex = parts
            if not iter_str.isascii() or not iter_str.isdigit():
                return False
            iterations = int(iter_str)
            if iterations <= 0:
                return False
        elif len(parts) == 2:
            salt_hex, expected_hash_hex = parts
            iterations = LEGACY_PBKDF2_ITERATIONS
        else:
            return False
        salt = bytes.fromhex(salt_hex)
    except (AttributeError, ValueError):
        return False

    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(derived.hex(), expected_hash_hex)


# Creates a stateless HMAC-SHA256 signed token formatted as "<payload_b64>.<sig_b64>".
# Embedding "ver" (token_version) lets the server revoke all active tokens for a user simply by
# incrementing one integer column on the users row instead of storing a growing blocklist table.
def create_token(user_id: int, username: str, token_version: int) -> str:
    payload = {
        "user_id": user_id,
        "username": username,
        "ver": token_version,
        "exp": int(time.time()) + TOKEN_TTL_SECONDS,
    }
    payload_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    signature = _sign(payload_b64)
    return f"{payload_b64}.{signature}"


# Validates a signed token's structure, HMAC signature, version claim, and expiration time.
# Returns the decoded payload dict when valid, or None if tampered with, malformed, expired,
# or missing an integer "ver" claim (rejecting older tokens issued before revocation support).
def verify_token(token: str) -> dict | None:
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
        ver = payload["ver"]
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        return None

    if isinstance(user_id, bool) or not isinstance(user_id, int):
        return None
    if isinstance(ver, bool) or not isinstance(ver, int):
        return None
    if isinstance(exp, bool) or not isinstance(exp, (int, float)):
        return None
    if time.time() >= exp:
        return None

    return payload


# Removes user accounts that have been inactive for more than 365 days and have no group memberships.
# Preserving users who belong to any group avoids FOREIGN KEY constraint failed crashes on expenses,
# splits, and settlements referencing members(id) and protects existing group balance histories.
def cleanup_inactive_users(conn):
    conn.execute(
        """
        DELETE FROM users
        WHERE last_active_at < datetime('now', '-365 days')
          AND id NOT IN (SELECT user_id FROM members)
        """
    )
    conn.commit()
