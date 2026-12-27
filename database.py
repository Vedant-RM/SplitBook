from __future__ import annotations

# This file handles all setup and connection logic for the database.
# It uses Turso (libsql) when TURSO_DATABASE_URL is configured and falls back to local SQLite
# (expenses.db) otherwise, exposing a consistent sqlite3-like interface to the rest of the app.

# Import standard library OS, path, SQLite, threading, and timing utilities.
import os
import sqlite3
import threading
import time
from pathlib import Path

DB_NAME = "expenses.db"
REPLICA_PATH = Path(__file__).resolve().parent / "splitbook_replica.db"

_replica_lock = threading.RLock()
_replica_conn = None
_replica_config = None


# Reads KEY=VALUE pairs from a local .env file using only the standard library so Turso
# credentials work locally without extra packages. setdefault preserves real env vars.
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

_CONSTRAINT_ERROR_MARKERS = (
    "constraint failed",
    "unique constraint",
    "foreign key constraint",
    "check constraint",
    "not null constraint",
)

_BUSY_ERROR_MARKERS = (
    "sqlite_busy",
    "database is locked",
    "interactive transaction was rolled back",
    "stream was idle for too long",
)

_READ_RETRY_DELAYS = (0.15, 0.35)


# Detects transient SQLite/Turso lock or idle-stream rollback errors so callers can
# handle them safely instead of failing non-critical operations or masking original errors.
def is_transient_busy_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in _BUSY_ERROR_MARKERS)


# Returns True for standalone read/PRAGMA statements that are safe to retry on transient busy errors.
def _is_retryable_statement(sql: str) -> bool:
    for line in sql.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        first_word = stripped.split(None, 1)[0].upper()
        return first_word in ("SELECT", "PRAGMA")
    return False


# Normalizes libsql constraint errors into sqlite3.IntegrityError so existing
# `except sqlite3.IntegrityError:` handlers in main.py (e.g. duplicate username/group/member)
# keep returning HTTP 409 without needing database-specific exception handling in routes.
def _reraise_constraint_error(exc: Exception) -> None:
    message = str(exc).lower()
    if any(marker in message for marker in _CONSTRAINT_ERROR_MARKERS):
        raise sqlite3.IntegrityError(str(exc)) from exc
    raise exc


# Lightweight cursor and connection wrappers around libsql.
# libsql returns plain tuples instead of sqlite3.Row objects, so mapping cursor.description column
# names into dicts lets main.py keep using row["column"] identically across SQLite and Turso.
class _TursoCursor:
    def __init__(self, raw_cursor, raw_conn=None):
        self._cursor = raw_cursor
        self._raw_conn = raw_conn

    def _row_to_dict(self, row):
        if row is None or isinstance(row, dict):
            return row
        description = self._cursor.description
        if not description:
            return row
        return {col[0]: value for col, value in zip(description, row)}

    def execute(self, sql: str, params=()):
        in_tx = bool(getattr(self._raw_conn, "in_transaction", False))
        can_retry = not in_tx and _is_retryable_statement(sql)
        attempts = len(_READ_RETRY_DELAYS) + 1 if can_retry else 1

        for attempt in range(attempts):
            try:
                if params:
                    self._cursor.execute(sql, params)
                else:
                    self._cursor.execute(sql)
                return self
            except sqlite3.IntegrityError:
                raise
            except Exception as exc:
                if can_retry and attempt < len(_READ_RETRY_DELAYS) and is_transient_busy_error(exc):
                    time.sleep(_READ_RETRY_DELAYS[attempt])
                    continue
                _reraise_constraint_error(exc)

    def executemany(self, sql: str, seq_of_params):
        try:
            self._cursor.executemany(sql, seq_of_params)
            return self
        except sqlite3.IntegrityError:
            raise
        except Exception as exc:
            _reraise_constraint_error(exc)

    def fetchone(self):
        return self._row_to_dict(self._cursor.fetchone())

    def fetchall(self):
        return [self._row_to_dict(row) for row in self._cursor.fetchall()]

    @property
    def description(self):
        return self._cursor.description

    @property
    def lastrowid(self):
        return self._cursor.lastrowid

    @property
    def rowcount(self):
        return self._cursor.rowcount

    def close(self):
        if hasattr(self._cursor, "close"):
            self._cursor.close()


class _TursoConnection:
    def __init__(self, raw_conn, lock=None):
        self._conn = raw_conn
        self._lock = lock
        self._closed = False

    def cursor(self) -> _TursoCursor:
        return _TursoCursor(self._conn.cursor(), self._conn)

    def execute(self, sql: str, params=()) -> _TursoCursor:
        return self.cursor().execute(sql, params)

    def executemany(self, sql: str, seq_of_params) -> _TursoCursor:
        return self.cursor().executemany(sql, seq_of_params)

    def sync(self):
        return self._conn.sync()

    def commit(self):
        try:
            return self._conn.commit()
        except sqlite3.IntegrityError:
            raise
        except Exception as exc:
            _reraise_constraint_error(exc)

    def rollback(self):
        try:
            return self._conn.rollback()
        except Exception as exc:
            # Turso may already have rolled back an expired stream; ignore that so the original error surfaces.
            if is_transient_busy_error(exc):
                return None
            raise

    def close(self):
        if self._closed:
            return None
        self._closed = True
        if self._lock is None:
            return self._conn.close()
        try:
            # Guard against leaking an uncommitted transaction into the next request reusing this handle.
            if getattr(self._conn, "in_transaction", False):
                self.rollback()
        except Exception:
            pass
        finally:
            self._lock.release()
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            if exc_type is None:
                self.commit()
            else:
                self.rollback()
        finally:
            self.close()
        return False


# Returns a database connection for the current operation.
# When TURSO_DATABASE_URL is set:
#   - On Vercel (os.getenv("VERCEL") set), connects directly to Turso per request with no local
#     replica file so every serverless container immediately sees writes from other containers.
#   - Locally, reuses a single Turso Embedded Replica (splitbook_replica.db) guarded by an RLock
#     (acquired here, released on close()/__exit__) so FastAPI's threadpool never hits lock errors
#     or mixes transactions, and PRAGMA foreign_keys = ON only runs once on connection startup.
# Otherwise falls back to a fresh local SQLite connection (expenses.db).
def get_connection():
    global _replica_conn, _replica_config
    turso_url = os.getenv("TURSO_DATABASE_URL", "").strip()
    if turso_url:
        turso_token = os.getenv("TURSO_AUTH_TOKEN", "").strip()
        if not turso_token:
            raise RuntimeError(
                "TURSO_AUTH_TOKEN environment variable must be set when TURSO_DATABASE_URL is configured."
            )
        if os.getenv("VERCEL"):
            import libsql

            raw_conn = libsql.connect(turso_url, auth_token=turso_token)
            conn = _TursoConnection(raw_conn)
            try:
                cursor = conn.execute("PRAGMA foreign_keys = ON;")
                cursor.close()
            except BaseException:
                try:
                    raw_conn.close()
                except Exception:
                    pass
                raise
            return conn

        config = (str(REPLICA_PATH), turso_url, turso_token)
        _replica_lock.acquire()
        try:
            if _replica_conn is None or _replica_config != config:
                import libsql

                if _replica_conn is not None:
                    try:
                        _replica_conn.close()
                    except Exception:
                        pass
                    _replica_conn = None
                    _replica_config = None

                raw_conn = libsql.connect(
                    str(REPLICA_PATH),
                    sync_url=turso_url,
                    auth_token=turso_token,
                )
                try:
                    cursor = raw_conn.execute("PRAGMA foreign_keys = ON;")
                    if hasattr(cursor, "close"):
                        cursor.close()
                except BaseException:
                    try:
                        raw_conn.close()
                    except Exception:
                        pass
                    raise
                _replica_conn = raw_conn
                _replica_config = config
            return _TursoConnection(_replica_conn, lock=_replica_lock)
        except BaseException:
            _replica_lock.release()
            raise

    conn = sqlite3.connect(DB_NAME, timeout=5.0)
    # row_factory lets us access query results by column name (like a dict) instead of numeric index
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


# Pulls the latest state from Turso into the local embedded replica.
# No-op on Vercel (direct remote connections) and in local SQLite fallback mode.
def sync_replica() -> None:
    if os.getenv("VERCEL") or not os.getenv("TURSO_DATABASE_URL", "").strip():
        return
    conn = get_connection()
    try:
        conn.sync()
    finally:
        conn.close()


# Creates all database tables if they do not already exist and commits the schema.
# Syncs the embedded replica once first (outside Vercel) so fresh deployments pull the latest
# Turso state before DDL. Runs each DDL statement via conn.execute(...) instead of
# executescript(...) so initialization works reliably on both local SQLite and Turso connections.
def init_db():
    conn = get_connection()
    try:
        if not os.getenv("VERCEL") and hasattr(conn, "sync"):
            conn.sync()

        # Stores user accounts; username is UNIQUE COLLATE NOCASE to prevent duplicates differing only by case,
        # password_hash holds a hashed password (never plaintext), token_version enables stateless logout/revocation
        # without a growing blocklist table, and timestamps track signup and activity.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                token_version INTEGER NOT NULL DEFAULT 1,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                last_active_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        # Safely migrate existing databases created before token_version existed.
        # Using ALTER TABLE preserves all existing users, groups, and ledger data instead of dropping tables.
        user_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(users)").fetchall()
        }
        if "token_version" not in user_columns:
            conn.execute(
                "ALTER TABLE users ADD COLUMN token_version INTEGER NOT NULL DEFAULT 1"
            )

        # Stores expense-splitting groups; name is UNIQUE COLLATE NOCASE so group name + join_code_hash uniquely
        # identifies a group without storing join codes in plaintext.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS groups (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                join_code_hash TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        # Stores memberships linking users to groups; UNIQUE(group_id, user_id) prevents the same user from
        # joining a group twice while still allowing them to belong to multiple different groups.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS members (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                group_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                UNIQUE(group_id, user_id),
                FOREIGN KEY (group_id) REFERENCES groups(id) ON DELETE CASCADE,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )

        # Stores individual expenses linked to a group and the member who paid;
        # REAL stores rupee values with decimals (e.g., 133.34).
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS expenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                group_id INTEGER NOT NULL,
                paid_by INTEGER NOT NULL,
                amount_rupees REAL NOT NULL,
                description TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (group_id) REFERENCES groups(id) ON DELETE CASCADE,
                FOREIGN KEY (paid_by) REFERENCES members(id)
            )
            """
        )

        # Stores how each expense is divided among members;
        # REAL stores each participant's share in rupees with decimals (e.g., 66.67).
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS expense_splits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                expense_id INTEGER NOT NULL,
                member_id INTEGER NOT NULL,
                amount_rupees REAL NOT NULL,
                FOREIGN KEY (expense_id) REFERENCES expenses(id) ON DELETE CASCADE,
                FOREIGN KEY (member_id) REFERENCES members(id)
            )
            """
        )

        # Stores recorded repayments between members separately from expenses so paying off a debt
        # does not inflate the group's total spending or confuse repayments with new shared costs.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS settlements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                group_id INTEGER NOT NULL,
                from_member_id INTEGER NOT NULL,
                to_member_id INTEGER NOT NULL,
                amount_rupees REAL NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (group_id) REFERENCES groups(id) ON DELETE CASCADE,
                FOREIGN KEY (from_member_id) REFERENCES members(id),
                FOREIGN KEY (to_member_id) REFERENCES members(id)
            )
            """
        )

        # Stores per-user alerts (optionally tied to a group); SQLite has no native boolean type,
        # so is_read uses integers where 0 means unread and 1 means read.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                group_id INTEGER,
                message TEXT NOT NULL,
                is_read INTEGER NOT NULL DEFAULT 0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (group_id) REFERENCES groups(id) ON DELETE CASCADE
            )
            """
        )

        conn.commit()
    finally:
        conn.close()
