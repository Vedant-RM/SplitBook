# This file defines the FastAPI web server and all HTTP endpoints for the expense splitter.
# It initializes the database on startup, validates incoming request bodies, and translates
# between JSON API requests and SQLite queries using helpers from database.py.

# Import standard library tools, FastAPI framework components, Pydantic validation helpers,
# and our local database module so the API routes can handle requests and talk to SQLite.
import heapq
import os
import re
import sqlite3
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

import auth
import database

# Lightweight in-memory sliding-window rate limiter keyed by (client_ip, bucket).
# Uses X-Forwarded-For (first hop) behind reverse proxies like Render so users don't share one bucket.
# A sliding window prevents burst spikes at fixed-window boundaries, time.monotonic() avoids clock
# jumps, and pruning empty/stale buckets keeps memory bounded over long uptimes.
_rate_limit_buckets: dict[tuple[str, str], deque[float]] = defaultdict(deque)


def check_rate_limit(
    request: Request,
    bucket: str,
    max_requests: int,
    window_seconds: int = 60,
) -> None:
    forwarded_for = request.headers.get("x-forwarded-for", "")
    client_ip = forwarded_for.split(",", 1)[0].strip() or (
        request.client.host if request.client else "unknown"
    )
    now = time.monotonic()
    cutoff = now - window_seconds

    if len(_rate_limit_buckets) > 500:
        stale_keys = []
        for k, q in _rate_limit_buckets.items():
            while q and q[0] <= cutoff:
                q.popleft()
            if not q:
                stale_keys.append(k)
        for k in stale_keys:
            del _rate_limit_buckets[k]

    key = (client_ip, bucket)
    timestamps = _rate_limit_buckets.get(key)
    if timestamps is not None:
        while timestamps and timestamps[0] <= cutoff:
            timestamps.popleft()
        if not timestamps:
            del _rate_limit_buckets[key]
            timestamps = None

    if timestamps is not None and len(timestamps) >= max_requests:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please try again later.",
            headers={"Retry-After": str(window_seconds)},
        )

    if timestamps is None:
        timestamps = deque()
        _rate_limit_buckets[key] = timestamps
    timestamps.append(now)


# Precomputed once at startup so login requests for unknown usernames still perform full PBKDF2
# verification. Running a dummy check equalizes response times with wrong-password attempts and
# prevents attackers from enumerating valid usernames via a timing side-channel.
DUMMY_PASSWORD_HASH = auth.hash_password("dummy-password-for-timing")


# Runs startup logic when the server boots and handles teardown when it shuts down.
# Calling init_db() before yield ensures the required tables exist before any request is handled,
# and running cleanup_inactive_users purges accounts idle for over 365 days on startup.
# Skipped on Vercel where the Turso schema is already initialized to avoid cold-start overhead.
@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.getenv("VERCEL"):
        database.init_db()
        conn = database.get_connection()
        try:
            auth.cleanup_inactive_users(conn)
        finally:
            conn.close()
    yield


# Create the FastAPI application and attach the lifespan hook so startup runs automatically.
app = FastAPI(lifespan=lifespan)

# Serve static assets and the SPA entry page directly from FastAPI so the frontend and JSON API
# share the exact same origin (scheme, host, and port), avoiding cross-origin (CORS) issues.
STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


# Defines and validates the JSON body for signup and login requests.
# Strips username before length validation while preserving password exactly so leading/trailing
# spaces remain significant. Capping username/password lengths blocks oversized payloads and prevents
# CPU exhaustion during PBKDF2 hashing on absurdly long passwords.
class AuthRequest(BaseModel):
    username: str = Field(min_length=3, max_length=50)
    password: str = Field(min_length=8, max_length=128)

    @field_validator("username", mode="before")
    @classmethod
    def strip_username(cls, value):
        if isinstance(value, str):
            return value.strip()
        return value


# Creates a new user account with a salted password hash and returns HTTP 201 with an auth token.
# Catches IntegrityError from the UNIQUE COLLATE NOCASE username constraint to return a clear HTTP 409.
@app.post("/auth/signup", status_code=201)
def signup(payload: AuthRequest, request: Request):
    check_rate_limit(request, bucket="signup", max_requests=5, window_seconds=60)
    password_hash = auth.hash_password(payload.password)
    conn = database.get_connection()
    try:
        try:
            cursor = conn.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (payload.username, password_hash),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            raise HTTPException(
                status_code=409,
                detail="Username already exists",
            )
        user_id = cursor.lastrowid
    finally:
        conn.close()

    return {
        "id": user_id,
        "username": payload.username,
        "token": auth.create_token(user_id, payload.username, token_version=1),
    }


# Authenticates an existing user, refreshes last_active_at, and returns a signed token.
# Purges 365-day inactive accounts first and returns a generic 401 message on failure
# so attackers cannot tell whether the username or the password was wrong.
@app.post("/auth/login")
def login(payload: AuthRequest, request: Request):
    check_rate_limit(request, bucket="login", max_requests=5, window_seconds=60)
    conn = database.get_connection()
    try:
        auth.cleanup_inactive_users(conn)

        user = conn.execute(
            "SELECT id, username, password_hash, token_version FROM users WHERE username = ?",
            (payload.username,),
        ).fetchone()
        if user is None:
            auth.verify_password(payload.password, DUMMY_PASSWORD_HASH)
            raise HTTPException(
                status_code=401,
                detail="Invalid username or password",
            )
        if not auth.verify_password(payload.password, user["password_hash"]):
            raise HTTPException(
                status_code=401,
                detail="Invalid username or password",
            )

        conn.execute(
            "UPDATE users SET last_active_at = CURRENT_TIMESTAMP WHERE id = ?",
            (user["id"],),
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "id": user["id"],
        "username": user["username"],
        "token": auth.create_token(
            user["id"], user["username"], token_version=user["token_version"]
        ),
    }


# Define FastAPI's HTTP Bearer scheme so Swagger UI shows an Authorize button
# and routes can automatically extract tokens from the "Authorization: Bearer <token>" header.
security = HTTPBearer()


# Shared auth dependency passed into protected routes via Depends(get_current_user).
# Running this check in one reusable function verifies the token, confirms the user still exists
# (catching accounts purged after 365 days), and checks token_version to reject revoked tokens.
# last_active_at is refreshed at most once per UTC day (not on every request) so concurrent GET calls
# stay pure reads and don't contend for Turso/SQLite write locks (since cleanup only checks 365 days).
def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> dict:
    payload = auth.verify_token(credentials.credentials)
    if payload is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token",
        )
    user_id = payload["user_id"]

    conn = database.get_connection()
    try:
        user = conn.execute(
            "SELECT id, username, token_version, last_active_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        if user is None:
            raise HTTPException(
                status_code=401,
                detail="User not found or account expired",
            )
        if payload.get("ver") != user["token_version"]:
            raise HTTPException(
                status_code=401,
                detail="Token has been revoked",
            )

        last_active_at = user["last_active_at"]
        today_utc = datetime.now(timezone.utc).date().isoformat()
        if last_active_at is None or str(last_active_at)[:10] != today_utc:
            try:
                conn.execute(
                    "UPDATE users SET last_active_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (user_id,),
                )
                conn.commit()
            except Exception as exc:
                if database.is_transient_busy_error(exc):
                    conn.rollback()
                else:
                    raise

        return {"id": user["id"], "username": user["username"]}
    finally:
        conn.close()


# Logs out the authenticated user by incrementing token_version on their users row.
# Checking token_version on each request invalidates every previously issued token immediately
# without maintaining a growing token blocklist table that would otherwise need periodic pruning.
@app.post("/auth/logout")
def logout(current_user: dict = Depends(get_current_user)):
    conn = database.get_connection()
    try:
        conn.execute(
            "UPDATE users SET token_version = token_version + 1, last_active_at = CURRENT_TIMESTAMP WHERE id = ?",
            (current_user["id"],),
        )
        conn.commit()
    finally:
        conn.close()
    return {"message": "Logged out successfully"}


# Defines and validates the JSON body for creating a group.
# Strips whitespace before checking bounds so blank or padded names/join codes cannot slip past
# min_length, and max_length caps prevent oversized storage payloads and PBKDF2 hashing abuse.
# Pydantic validates incoming JSON payloads (types and constraints) before the route runs.
class GroupCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    join_code: str = Field(min_length=6, max_length=64)

    @field_validator("name", "join_code", mode="before")
    @classmethod
    def strip_fields(cls, value):
        if isinstance(value, str):
            return value.strip()
        return value


# Defines and validates the JSON body for joining an existing group by name and join code.
# Strips whitespace before checking length bounds to reject blank inputs and prevent oversized
# payloads or excessive PBKDF2 work when verifying arbitrary caller-supplied join codes.
class GroupJoin(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    join_code: str = Field(min_length=1, max_length=64)

    @field_validator("name", "join_code", mode="before")
    @classmethod
    def strip_fields(cls, value):
        if isinstance(value, str):
            return value.strip()
        return value


# Creates a new password-protected group and automatically adds the creator as its first member.
# Reusing auth.hash_password for join_code avoids storing join codes in plaintext and keeps the
# group insert + creator membership insert in one transaction so a group is never created ownerless.
@app.post("/groups", status_code=201)
def create_group(group: GroupCreate, current_user: dict = Depends(get_current_user)):
    join_code_hash = auth.hash_password(group.join_code)
    conn = database.get_connection()
    try:
        try:
            # Parameterized queries (?) separate SQL code from user input to prevent SQL injection
            cursor = conn.execute(
                "INSERT INTO groups (name, join_code_hash) VALUES (?, ?)",
                (group.name, join_code_hash),
            )
            group_id = cursor.lastrowid
            conn.execute(
                "INSERT INTO members (group_id, user_id, name) VALUES (?, ?, ?)",
                (group_id, current_user["id"], current_user["username"]),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            conn.rollback()
            raise HTTPException(
                status_code=409,
                detail="Group name already exists",
            )
        except Exception:
            conn.rollback()
            raise
    finally:
        conn.close()
    return {"id": group_id, "name": group.name}


# Adds the logged-in user to an existing group after verifying its name and join code.
# Uses a generic 401 message so callers cannot tell whether the group name or join code was wrong,
# and catches UNIQUE(group_id, user_id) violations as HTTP 409 if the user already belongs to it.
@app.post("/groups/join")
def join_group(payload: GroupJoin, request: Request, current_user: dict = Depends(get_current_user)):
    check_rate_limit(request, bucket="group_join", max_requests=5, window_seconds=60)
    conn = database.get_connection()
    try:
        group = conn.execute(
            "SELECT id, name, join_code_hash FROM groups WHERE name = ?",
            (payload.name,),
        ).fetchone()
        if group is None or not auth.verify_password(payload.join_code, group["join_code_hash"]):
            raise HTTPException(
                status_code=401,
                detail="Invalid group name or join code",
            )

        try:
            cursor = conn.execute(
                "INSERT INTO members (group_id, user_id, name) VALUES (?, ?, ?)",
                (group["id"], current_user["id"], current_user["username"]),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            raise HTTPException(
                status_code=409,
                detail="You are already a member of this group",
            )
        member_id = cursor.lastrowid
    finally:
        conn.close()

    return {
        "group_id": group["id"],
        "name": group["name"],
        "member_id": member_id,
    }


# Lists only the groups that the logged-in user belongs to, ordered by groups.id ASC.
# Explicitly selects id, name, created_at, and your_member_id so join_code_hash is never exposed.
@app.get("/groups")
def list_groups(current_user: dict = Depends(get_current_user)):
    conn = database.get_connection()
    try:
        rows = conn.execute(
            """
            SELECT g.id, g.name, g.created_at, m.id AS your_member_id
            FROM groups AS g
            JOIN members AS m ON g.id = m.group_id
            WHERE m.user_id = ?
            ORDER BY g.id ASC
            """,
            (current_user["id"],),
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]


# Checks that the requested group exists and that the logged-in user belongs to it, returning their member_id.
# Status codes convey distinct failures: 401 (from get_current_user) means missing/invalid login,
# 404 means the group itself does not exist, and 403 means you are logged in but lack permission.
# Returning member_id lets write routes enforce strict ownership server-side rather than trusting the client.
def require_group_member(conn, group_id: int, user_id: int) -> int:
    group = conn.execute(
        "SELECT id FROM groups WHERE id = ?",
        (group_id,),
    ).fetchone()
    if group is None:
        raise HTTPException(status_code=404, detail="Group not found")

    membership = conn.execute(
        "SELECT id FROM members WHERE group_id = ? AND user_id = ?",
        (group_id, user_id),
    ).fetchone()
    if membership is None:
        raise HTTPException(
            status_code=403,
            detail="You are not a member of this group",
        )
    return membership["id"]


# Lists all members belonging to the specified group as JSON-friendly dicts.
# Requires login (401) and group membership (404/403) before returning member details.
@app.get("/groups/{group_id}/members")
def list_members(group_id: int, current_user: dict = Depends(get_current_user)):
    conn = database.get_connection()
    try:
        require_group_member(conn, group_id, current_user["id"])

        rows = conn.execute(
            "SELECT id, group_id, name FROM members WHERE group_id = ? ORDER BY id ASC",
            (group_id,),
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]


# Represents a single member's share when an expense uses exact (custom) amounts.
# Numeric caps (gt=0, le=1_000_000, allow_inf_nan=False) block non-finite values (NaN/Inf) and
# extreme amounts that could corrupt balances or overflow calculations, then round to 2 decimals.
class ExactSplit(BaseModel):
    member_id: int
    amount_rupees: float = Field(gt=0, le=1_000_000, allow_inf_nan=False)

    @field_validator("amount_rupees")
    @classmethod
    def round_amount(cls, value: float) -> float:
        rounded = round(value, 2)
        if rounded <= 0:
            raise ValueError("amount_rupees must be at least 0.01")
        return rounded


# Defines and validates the JSON body for recording or updating an expense in a group.
# Restricting split_type with Literal catches invalid modes early; Pydantic length and numeric caps
# reject oversized descriptions, non-finite floats (NaN/Inf), and unrealistic amounts before they can
# abuse storage or corrupt ledger math.
class ExpenseCreate(BaseModel):
    paid_by: int
    amount_rupees: float = Field(gt=0, le=1_000_000, allow_inf_nan=False)
    description: str = Field(min_length=1, max_length=200)
    split_type: Literal["equal", "exact"]
    splits: Optional[List[ExactSplit]] = None
    participant_ids: Optional[List[int]] = None

    @field_validator("amount_rupees")
    @classmethod
    def round_amount(cls, value: float) -> float:
        rounded = round(value, 2)
        if rounded <= 0:
            raise ValueError("amount_rupees must be at least 0.01")
        return rounded

    @field_validator("description", mode="before")
    @classmethod
    def strip_description(cls, value):
        if isinstance(value, str):
            return value.strip()
        return value


# Validates the payer and computes the per-member split list for an expense in a group.
# Extracted so POST and PUT share identical validation and rounding/remainder rules without duplicating code.
def validate_and_build_expense_splits(conn, group_id: int, expense: ExpenseCreate) -> list[dict]:
    # Fetch group member IDs ordered by id ASC so equal-split remainders go out in a predictable order.
    member_rows = conn.execute(
        "SELECT id FROM members WHERE group_id = ? ORDER BY id ASC",
        (group_id,),
    ).fetchall()
    member_ids = [row["id"] for row in member_rows]
    member_id_set = set(member_ids)

    if expense.paid_by not in member_id_set:
        raise HTTPException(
            status_code=400,
            detail="Payer must be a member of this group",
        )

    # Build the per-member split list according to the chosen split mode.
    if expense.split_type == "equal":
        # When participant_ids is omitted (None), split across all members in the group.
        # Otherwise validate against empty lists, duplicates (which would double-charge a member),
        # and outsiders (which would leak/assign debt across groups), then sort ascending so any
        # extra ₹0.01 remainder always goes to the same lowest-ID participants.
        if expense.participant_ids is None:
            selected_ids = member_ids
        else:
            if not expense.participant_ids:
                raise HTTPException(
                    status_code=400,
                    detail="participant_ids must not be empty",
                )
            if len(set(expense.participant_ids)) != len(expense.participant_ids):
                raise HTTPException(
                    status_code=400,
                    detail="Duplicate member_id in participant_ids",
                )
            if any(mid not in member_id_set for mid in expense.participant_ids):
                raise HTTPException(
                    status_code=400,
                    detail="All participant_ids must belong to this group",
                )
            selected_ids = sorted(expense.participant_ids)

        # Convert rupees temporarily to integer paise (round(amount_rupees * 100)) so integer
        # division (//) and remainder (%) can distribute extra ₹0.01 pieces to the first member(s)
        # (by ascending id) without floating-point errors, then convert back to rupees (/ 100).
        total_paise = round(expense.amount_rupees * 100)
        base_share = total_paise // len(selected_ids)
        remainder = total_paise % len(selected_ids)
        return [
            {
                "member_id": member_id,
                "amount_rupees": round((base_share + (1 if index < remainder else 0)) / 100, 2),
            }
            for index, member_id in enumerate(selected_ids)
        ]

    # For exact splits, reject missing/empty lists, duplicate members, outsiders,
    # and totals that don't match amount_rupees (rounded to 2 decimals) so the ledger stays balanced.
    if not expense.splits:
        raise HTTPException(
            status_code=400,
            detail="splits must be provided and non-empty for exact split_type",
        )

    seen_member_ids = set()
    for split in expense.splits:
        if split.member_id in seen_member_ids:
            raise HTTPException(
                status_code=400,
                detail="Duplicate member_id in splits",
            )
        if split.member_id not in member_id_set:
            raise HTTPException(
                status_code=400,
                detail="All split members must belong to this group",
            )
        seen_member_ids.add(split.member_id)

    if round(sum(s.amount_rupees for s in expense.splits), 2) != round(expense.amount_rupees, 2):
        raise HTTPException(
            status_code=400,
            detail="Sum of split amounts must equal amount_rupees",
        )

    return [
        {"member_id": s.member_id, "amount_rupees": s.amount_rupees}
        for s in expense.splits
    ]


# Records an expense along with every member's share and returns HTTP 201 with the saved details.
# Enforces login (401) and group membership (404/403), then validates payer and split rules before writing anything.
@app.post("/groups/{group_id}/expenses", status_code=201)
def create_expense(
    group_id: int,
    expense: ExpenseCreate,
    current_user: dict = Depends(get_current_user),
):
    conn = database.get_connection()
    try:
        your_member_id = require_group_member(conn, group_id, current_user["id"])
        if expense.paid_by != your_member_id:
            raise HTTPException(
                status_code=403,
                detail="You can only add expenses that you paid for",
            )
        split_rows = validate_and_build_expense_splits(conn, group_id, expense)

        # Insert the expense and all of its split rows in a single transaction, committing once.
        # If any insert fails, rollback undoes the whole operation so we never end up with
        # an expense row missing some or all of its corresponding split rows.
        try:
            cursor = conn.execute(
                "INSERT INTO expenses (group_id, paid_by, amount_rupees, description) VALUES (?, ?, ?, ?)",
                (group_id, expense.paid_by, expense.amount_rupees, expense.description),
            )
            expense_id = cursor.lastrowid
            conn.executemany(
                "INSERT INTO expense_splits (expense_id, member_id, amount_rupees) VALUES (?, ?, ?)",
                [
                    (expense_id, split["member_id"], split["amount_rupees"])
                    for split in split_rows
                ],
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    finally:
        conn.close()

    return {
        "id": expense_id,
        "group_id": group_id,
        "paid_by": expense.paid_by,
        "amount_rupees": expense.amount_rupees,
        "description": expense.description,
        "splits": split_rows,
    }


# Updates an existing expense and replaces its splits in a single transaction.
# Ownership is enforced server-side (paid_by == your_member_id) because hiding buttons in a UI does not
# stop callers from sending direct HTTP requests to edit someone else's expense.
@app.put("/groups/{group_id}/expenses/{expense_id}")
def update_expense(
    group_id: int,
    expense_id: int,
    expense: ExpenseCreate,
    current_user: dict = Depends(get_current_user),
):
    conn = database.get_connection()
    try:
        your_member_id = require_group_member(conn, group_id, current_user["id"])

        existing = conn.execute(
            "SELECT id, paid_by FROM expenses WHERE id = ? AND group_id = ?",
            (expense_id, group_id),
        ).fetchone()
        if existing is None:
            raise HTTPException(status_code=404, detail="Expense not found")
        if existing["paid_by"] != your_member_id:
            raise HTTPException(
                status_code=403,
                detail="Only the member who paid for this expense can edit it",
            )
        if expense.paid_by != your_member_id:
            raise HTTPException(
                status_code=403,
                detail="You cannot reassign an expense to another member",
            )

        split_rows = validate_and_build_expense_splits(conn, group_id, expense)

        try:
            conn.execute(
                """
                UPDATE expenses
                SET paid_by = ?, amount_rupees = ?, description = ?
                WHERE id = ? AND group_id = ?
                """,
                (expense.paid_by, expense.amount_rupees, expense.description, expense_id, group_id),
            )
            conn.execute(
                "DELETE FROM expense_splits WHERE expense_id = ?",
                (expense_id,),
            )
            conn.executemany(
                "INSERT INTO expense_splits (expense_id, member_id, amount_rupees) VALUES (?, ?, ?)",
                [
                    (expense_id, split["member_id"], split["amount_rupees"])
                    for split in split_rows
                ],
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    finally:
        conn.close()

    return {
        "id": expense_id,
        "group_id": group_id,
        "paid_by": expense.paid_by,
        "amount_rupees": expense.amount_rupees,
        "description": expense.description,
        "splits": split_rows,
    }


# Deletes an expense and its associated splits from a group.
# Ownership is enforced server-side (paid_by == your_member_id) so direct API calls cannot delete
# another member's expense, and filtering by group_id prevents cross-group deletes.
@app.delete("/groups/{group_id}/expenses/{expense_id}")
def delete_expense(
    group_id: int,
    expense_id: int,
    current_user: dict = Depends(get_current_user),
):
    conn = database.get_connection()
    try:
        your_member_id = require_group_member(conn, group_id, current_user["id"])

        existing = conn.execute(
            "SELECT id, paid_by FROM expenses WHERE id = ? AND group_id = ?",
            (expense_id, group_id),
        ).fetchone()
        if existing is None:
            raise HTTPException(status_code=404, detail="Expense not found")
        if existing["paid_by"] != your_member_id:
            raise HTTPException(
                status_code=403,
                detail="Only the member who paid for this expense can delete it",
            )

        try:
            conn.execute(
                "DELETE FROM expense_splits WHERE expense_id = ?",
                (expense_id,),
            )
            conn.execute(
                "DELETE FROM expenses WHERE id = ? AND group_id = ?",
                (expense_id, group_id),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    finally:
        conn.close()

    return {"deleted_expense_id": expense_id}


# Validates the optional YYYY-MM query parameter used to filter expenses and summaries by month.
# Using fullmatch with (0[1-9]|1[0-2]) rejects malformed strings like "2026-13", "2026-1", or trailing text.
def validate_month_param(month: Optional[str]) -> Optional[str]:
    if month is None:
        return None
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month):
        raise HTTPException(
            status_code=400,
            detail="Invalid month format; expected YYYY-MM",
        )
    return month


# Lists all expenses for a group (newest first), including the payer's name and each member's split.
# Enforces login (401) and group membership (404/403) so only members can view a group's expense history.
# Accepts an optional YYYY-MM month filter evaluated in IST rather than UTC.
@app.get("/groups/{group_id}/expenses")
def list_expenses(
    group_id: int,
    month: Optional[str] = None,
    current_user: dict = Depends(get_current_user),
):
    validate_month_param(month)

    conn = database.get_connection()
    try:
        require_group_member(conn, group_id, current_user["id"])

        # Shift created_at to IST (+5h30m) BEFORE applying strftime('%Y-%m', ...) so expenses recorded
        # late at night or just after midnight in India (between 00:00 and 05:29 IST on the 1st) land
        # in the correct local calendar month instead of the previous UTC month.
        month_clause = ""
        query_params: tuple = (group_id,)
        if month is not None:
            month_clause = " AND strftime('%Y-%m', datetime(e.created_at, '+5 hours', '+30 minutes')) = ?"
            query_params = (group_id, month)

        # Fetch all matching expenses along with the payer's name via JOIN, newest first.
        # SQLite stores CURRENT_TIMESTAMP in UTC by default, so we convert created_at to IST (UTC+5:30) at read time.
        expense_rows = conn.execute(
            f"""
            SELECT
                e.id,
                e.group_id,
                e.paid_by,
                m.name AS paid_by_name,
                e.amount_rupees,
                e.description,
                datetime(e.created_at, '+5 hours', '+30 minutes') AS created_at
            FROM expenses AS e
            JOIN members AS m ON e.paid_by = m.id
            WHERE e.group_id = ?{month_clause}
            ORDER BY e.id DESC
            """,
            query_params,
        ).fetchall()

        if not expense_rows:
            return []

        # Avoid an N+1 query: instead of running one SELECT per expense in a loop (which gets slow
        # as a group grows), fetch every split for the matching expenses in a single query.
        split_rows = conn.execute(
            f"""
            SELECT
                s.expense_id,
                s.member_id,
                m.name AS member_name,
                s.amount_rupees
            FROM expense_splits AS s
            JOIN expenses AS e ON s.expense_id = e.id
            JOIN members AS m ON s.member_id = m.id
            WHERE e.group_id = ?{month_clause}
            ORDER BY s.id ASC
            """,
            query_params,
        ).fetchall()
    finally:
        conn.close()

    # Group splits by expense_id in memory so each expense can attach its splits in O(1) lookup time.
    splits_by_expense = {}
    for row in split_rows:
        splits_by_expense.setdefault(row["expense_id"], []).append(
            {
                "member_id": row["member_id"],
                "member_name": row["member_name"],
                "amount_rupees": round(row["amount_rupees"], 2),
            }
        )

    return [
        {
            "id": row["id"],
            "group_id": row["group_id"],
            "paid_by": row["paid_by"],
            "paid_by_name": row["paid_by_name"],
            "amount_rupees": round(row["amount_rupees"], 2),
            "description": row["description"],
            "created_at": row["created_at"],
            "splits": splits_by_expense.get(row["id"], []),
        }
        for row in expense_rows
    ]


# Returns spending totals for a group and for the logged-in member, optionally filtered to one IST month.
# Settlements are intentionally excluded from total_group_spend_rupees because repaying an existing debt
# moves money between members without creating new spending — counting them would double-count expenses.
@app.get("/groups/{group_id}/summary")
def get_group_summary(
    group_id: int,
    month: Optional[str] = None,
    current_user: dict = Depends(get_current_user),
):
    validate_month_param(month)

    conn = database.get_connection()
    try:
        require_group_member(conn, group_id, current_user["id"])

        your_member_id = conn.execute(
            "SELECT id FROM members WHERE group_id = ? AND user_id = ?",
            (group_id, current_user["id"]),
        ).fetchone()["id"]

        # Shift created_at to IST before extracting YYYY-MM so the summary matches /expenses for the same month.
        month_clause = ""
        expense_params: tuple = (your_member_id, group_id)
        share_params: tuple = (group_id, your_member_id)
        if month is not None:
            month_clause = " AND strftime('%Y-%m', datetime(e.created_at, '+5 hours', '+30 minutes')) = ?"
            expense_params = (your_member_id, group_id, month)
            share_params = (group_id, your_member_id, month)

        expense_summary = conn.execute(
            f"""
            SELECT
                COUNT(*) AS expense_count,
                COALESCE(SUM(e.amount_rupees), 0) AS total_group_spend_rupees,
                COALESCE(SUM(CASE WHEN e.paid_by = ? THEN e.amount_rupees ELSE 0 END), 0) AS your_total_paid_rupees
            FROM expenses AS e
            WHERE e.group_id = ?{month_clause}
            """,
            expense_params,
        ).fetchone()

        share_summary = conn.execute(
            f"""
            SELECT COALESCE(SUM(es.amount_rupees), 0) AS your_total_share_rupees
            FROM expense_splits AS es
            JOIN expenses AS e ON es.expense_id = e.id
            WHERE e.group_id = ? AND es.member_id = ?{month_clause}
            """,
            share_params,
        ).fetchone()
    finally:
        conn.close()

    return {
        "group_id": group_id,
        "month": month,
        "expense_count": expense_summary["expense_count"],
        "total_group_spend_rupees": round(expense_summary["total_group_spend_rupees"], 2),
        "your_total_paid_rupees": round(expense_summary["your_total_paid_rupees"], 2),
        "your_total_share_rupees": round(share_summary["your_total_share_rupees"], 2),
    }


# Calculates each member's total paid, total owed, and net balance for a group (ordered by id ASC).
# Extracted as a shared helper so both /balances and /settlements reuse the exact same ledger queries
# without duplicating SQL or risking inconsistent numbers between the two endpoints.
# Balances are computed dynamically from expenses, splits, and settlements instead of stored in a separate
# column so they can never drift out of sync with the underlying ledger.
def calculate_group_balances(conn, group_id: int) -> list[dict]:
    # Load all group members ordered by id ASC and seed tracking dicts at 0.0
    # so members who haven't paid, split, or settled anything yet are still included.
    member_rows = conn.execute(
        "SELECT id, name FROM members WHERE group_id = ? ORDER BY id ASC",
        (group_id,),
    ).fetchall()
    total_paid_rupees = {row["id"]: 0.0 for row in member_rows}
    total_owed_rupees = {row["id"]: 0.0 for row in member_rows}
    settlement_adjustment = {row["id"]: 0.0 for row in member_rows}

    # Aggregate how much each member actually paid in one grouped query on expenses.
    paid_rows = conn.execute(
        """
        SELECT paid_by, SUM(amount_rupees) AS total_paid
        FROM expenses
        WHERE group_id = ?
        GROUP BY paid_by
        """,
        (group_id,),
    ).fetchall()
    for row in paid_rows:
        total_paid_rupees[row["paid_by"]] = round(row["total_paid"], 2)

    # Aggregate each member's total share across this group's expenses in one grouped JOIN query.
    owed_rows = conn.execute(
        """
        SELECT es.member_id, SUM(es.amount_rupees) AS total_owed
        FROM expense_splits AS es
        JOIN expenses AS e ON es.expense_id = e.id
        WHERE e.group_id = ?
        GROUP BY es.member_id
        """,
        (group_id,),
    ).fetchall()
    for row in owed_rows:
        total_owed_rupees[row["member_id"]] = round(row["total_owed"], 2)

    # Apply recorded settlements only to net balance (not total_paid/total_owed) so repayments
    # reduce debt without inflating the group's expense totals.
    settlement_rows = conn.execute(
        """
        SELECT from_member_id, to_member_id, amount_rupees
        FROM settlements
        WHERE group_id = ?
        """,
        (group_id,),
    ).fetchall()
    for row in settlement_rows:
        settlement_adjustment[row["from_member_id"]] = round(
            settlement_adjustment[row["from_member_id"]] + row["amount_rupees"], 2
        )
        settlement_adjustment[row["to_member_id"]] = round(
            settlement_adjustment[row["to_member_id"]] - row["amount_rupees"], 2
        )

    # Build the response in id ASC order, rounding all rupee totals to 2 decimal places.
    # Positive net_balance_rupees means owed money; negative means owes money.
    return [
        {
            "member_id": row["id"],
            "member_name": row["name"],
            "total_paid_rupees": round(total_paid_rupees[row["id"]], 2),
            "total_owed_rupees": round(total_owed_rupees[row["id"]], 2),
            "net_balance_rupees": round(
                total_paid_rupees[row["id"]]
                - total_owed_rupees[row["id"]]
                + settlement_adjustment[row["id"]],
                2,
            ),
        }
        for row in member_rows
    ]


# Simplifies a group's net balances into a minimal set of suggested transfers using greedy max-matching.
# Python's heapq only implements a min-heap (smallest item popped first), so we negate positive magnitudes
# when pushing to turn both heaps into max-heaps and always match the largest creditor with the largest debtor.
# Balances with abs(net) < 0.01 are ignored so floating-point dust never creates bogus ₹0.00 transfers.
def simplify_debts(balances: list[dict]) -> list[dict]:
    creditors = []
    debtors = []

    for entry in balances:
        if abs(entry["net_balance_rupees"]) < 0.01:
            continue
        net = round(entry["net_balance_rupees"], 2)
        if net > 0:
            heapq.heappush(creditors, (-net, entry["member_id"], entry["member_name"]))
        else:
            heapq.heappush(debtors, (-abs(net), entry["member_id"], entry["member_name"]))

    transfers = []

    # Repeatedly settle the largest remaining credit against the largest remaining debt
    # until no unsettled pairs remain, pushing back whichever side still has at least ₹0.01 left.
    while creditors and debtors:
        neg_credit, creditor_id, creditor_name = heapq.heappop(creditors)
        neg_debt, debtor_id, debtor_name = heapq.heappop(debtors)

        credit = -neg_credit
        debt = -neg_debt
        settled = round(min(credit, debt), 2)

        transfers.append(
            {
                "from_member_id": debtor_id,
                "from_member_name": debtor_name,
                "to_member_id": creditor_id,
                "to_member_name": creditor_name,
                "amount_rupees": settled,
            }
        )

        remaining_credit = round(credit - settled, 2)
        remaining_debt = round(debt - settled, 2)
        if remaining_credit >= 0.01:
            heapq.heappush(creditors, (-remaining_credit, creditor_id, creditor_name))
        if remaining_debt >= 0.01:
            heapq.heappush(debtors, (-remaining_debt, debtor_id, debtor_name))

    return transfers


# Returns each member's total paid, total owed, and net balance for a group (ordered by id ASC).
# Enforces login (401) and group membership (404/403), then delegates SQL aggregation to calculate_group_balances.
@app.get("/groups/{group_id}/balances")
def get_group_balances(group_id: int, current_user: dict = Depends(get_current_user)):
    conn = database.get_connection()
    try:
        require_group_member(conn, group_id, current_user["id"])

        return calculate_group_balances(conn, group_id)
    finally:
        conn.close()


# Returns suggested settlement transfers that bring every member's balance back to zero.
# Enforces login (401) and group membership (404/403), reuses calculate_group_balances, and simplifies with heaps.
@app.get("/groups/{group_id}/settlements")
def get_group_settlements(group_id: int, current_user: dict = Depends(get_current_user)):
    conn = database.get_connection()
    try:
        require_group_member(conn, group_id, current_user["id"])

        balances = calculate_group_balances(conn, group_id)
    finally:
        conn.close()

    return simplify_debts(balances)


# Defines and validates the JSON body for recording a repayment between group members.
# Numeric caps (gt=0, le=1_000_000, allow_inf_nan=False) prevent NaN/Inf and extreme repayments from
# corrupting balances. from_member_id is optional for backward compatibility and, when provided, is
# strictly verified server-side against the authenticated user's member_id to block impersonation.
class SettlementCreate(BaseModel):
    to_member_id: int
    amount_rupees: float = Field(gt=0, le=1_000_000, allow_inf_nan=False)
    from_member_id: Optional[int] = None

    @field_validator("amount_rupees")
    @classmethod
    def round_amount(cls, value: float) -> float:
        rounded = round(value, 2)
        if rounded <= 0:
            raise ValueError("amount_rupees must be at least 0.01")
        return rounded


# Records a repayment from the logged-in user to another group member and notifies the recipient.
# Enforcing ownership server-side (rejecting any mismatched from_member_id with 403) stops impersonation,
# and writing the settlement + notification in one transaction keeps both in sync.
@app.post("/groups/{group_id}/settlements", status_code=201)
def record_settlement(
    group_id: int,
    payload: SettlementCreate,
    current_user: dict = Depends(get_current_user),
):
    conn = database.get_connection()
    try:
        your_member_id = require_group_member(conn, group_id, current_user["id"])
        if payload.from_member_id is not None and payload.from_member_id != your_member_id:
            raise HTTPException(
                status_code=403,
                detail="You can only record settlements for your own payments",
            )

        # Look up the caller's own display name inside this group for the notification text.
        sender = conn.execute(
            "SELECT name FROM members WHERE id = ? AND group_id = ?",
            (your_member_id, group_id),
        ).fetchone()
        from_member_id = your_member_id
        from_name = sender["name"]

        # Verify the recipient belongs to this group and the sender is not paying themselves.
        receiver = conn.execute(
            "SELECT id, user_id FROM members WHERE id = ? AND group_id = ?",
            (payload.to_member_id, group_id),
        ).fetchone()
        if receiver is None:
            raise HTTPException(
                status_code=400,
                detail="Recipient must be a member of this group",
            )
        if payload.to_member_id == from_member_id:
            raise HTTPException(
                status_code=400,
                detail="You cannot record a settlement to yourself",
            )

        # Insert the settlement and its recipient notification atomically; roll back both if either fails.
        try:
            cursor = conn.execute(
                """
                INSERT INTO settlements (group_id, from_member_id, to_member_id, amount_rupees)
                VALUES (?, ?, ?, ?)
                """,
                (group_id, from_member_id, payload.to_member_id, payload.amount_rupees),
            )
            settlement_id = cursor.lastrowid

            receiver_user_id = receiver["user_id"]
            group_name = conn.execute(
                "SELECT name FROM groups WHERE id = ?",
                (group_id,),
            ).fetchone()["name"]

            message = (
                f"{from_name} paid you ₹{payload.amount_rupees:.2f} "
                f"in {group_name} to settle up."
            )
            conn.execute(
                """
                INSERT INTO notifications (user_id, group_id, message, is_read)
                VALUES (?, ?, ?, 0)
                """,
                (receiver_user_id, group_id, message),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    finally:
        conn.close()

    return {
        "id": settlement_id,
        "group_id": group_id,
        "from_member_id": from_member_id,
        "to_member_id": payload.to_member_id,
        "amount_rupees": payload.amount_rupees,
    }


# Returns the history of all recorded repayments in a group (newest first), including both names and IST time.
# We join and alias the members table twice (m_from and m_to) because SQL needs distinct names when a single
# row references two different people from the same table (the payer and the recipient).
@app.get("/groups/{group_id}/settlements/history")
def list_settlement_history(
    group_id: int,
    current_user: dict = Depends(get_current_user),
):
    conn = database.get_connection()
    try:
        require_group_member(conn, group_id, current_user["id"])

        rows = conn.execute(
            """
            SELECT
                s.id,
                s.group_id,
                s.from_member_id,
                m_from.name AS from_member_name,
                s.to_member_id,
                m_to.name AS to_member_name,
                s.amount_rupees,
                datetime(s.created_at, '+5 hours', '+30 minutes') AS created_at
            FROM settlements AS s
            JOIN members AS m_from ON s.from_member_id = m_from.id
            JOIN members AS m_to ON s.to_member_id = m_to.id
            WHERE s.group_id = ?
            ORDER BY s.id DESC
            """,
            (group_id,),
        ).fetchall()
    finally:
        conn.close()

    return [
        {
            "id": row["id"],
            "group_id": row["group_id"],
            "from_member_id": row["from_member_id"],
            "from_member_name": row["from_member_name"],
            "to_member_id": row["to_member_id"],
            "to_member_name": row["to_member_name"],
            "amount_rupees": round(row["amount_rupees"], 2),
            "created_at": row["created_at"],
        }
        for row in rows
    ]


# Deletes a recorded settlement from a group so balances revert as if the repayment never happened.
# Enforcing ownership server-side (from_member_id == your_member_id) prevents other members from undoing
# someone else's repayment via direct API calls, and deleting + notifying atomically keeps records consistent.
@app.delete("/groups/{group_id}/settlements/{settlement_id}")
def delete_settlement(
    group_id: int,
    settlement_id: int,
    current_user: dict = Depends(get_current_user),
):
    conn = database.get_connection()
    try:
        your_member_id = require_group_member(conn, group_id, current_user["id"])

        existing = conn.execute(
            """
            SELECT
                s.id,
                s.amount_rupees,
                s.from_member_id,
                s.to_member_id,
                m_from.user_id AS from_user_id,
                m_to.user_id AS to_user_id,
                g.name AS group_name
            FROM settlements AS s
            JOIN members AS m_from ON s.from_member_id = m_from.id
            JOIN members AS m_to ON s.to_member_id = m_to.id
            JOIN groups AS g ON s.group_id = g.id
            WHERE s.id = ? AND s.group_id = ?
            """,
            (settlement_id, group_id),
        ).fetchone()
        if existing is None:
            raise HTTPException(status_code=404, detail="Settlement not found")
        if existing["from_member_id"] != your_member_id:
            raise HTTPException(
                status_code=403,
                detail="Only the member who recorded this settlement can undo it",
            )

        # Notify the receiver that the sender undid their recorded settlement.
        notify_user_id = existing["to_user_id"]
        message = (
            f"{current_user['username']} removed a "
            f"₹{existing['amount_rupees']:.2f} settlement in {existing['group_name']}."
        )

        # Delete the settlement and create the notification atomically so both succeed or roll back together.
        try:
            conn.execute(
                "DELETE FROM settlements WHERE id = ? AND group_id = ?",
                (settlement_id, group_id),
            )
            conn.execute(
                """
                INSERT INTO notifications (user_id, group_id, message, is_read)
                VALUES (?, ?, ?, 0)
                """,
                (notify_user_id, group_id, message),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    finally:
        conn.close()

    return {"deleted_settlement_id": settlement_id}


# Returns all notifications belonging to the logged-in user (newest first).
# Converts SQLite's UTC CURRENT_TIMESTAMP into IST (UTC+5:30) at read time to match /expenses.
@app.get("/notifications")
def list_notifications(current_user: dict = Depends(get_current_user)):
    conn = database.get_connection()
    try:
        rows = conn.execute(
            """
            SELECT
                id,
                user_id,
                group_id,
                message,
                is_read,
                datetime(created_at, '+5 hours', '+30 minutes') AS created_at
            FROM notifications
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (current_user["id"],),
        ).fetchall()
    finally:
        conn.close()

    return [dict(row) for row in rows]


# Marks all unread notifications belonging to the logged-in user as read in one UPDATE.
# Scoping the UPDATE by user_id ensures callers can only clear their own unread alerts.
@app.post("/notifications/read-all")
def mark_all_notifications_read(current_user: dict = Depends(get_current_user)):
    conn = database.get_connection()
    try:
        cursor = conn.execute(
            "UPDATE notifications SET is_read = 1 WHERE user_id = ? AND is_read = 0",
            (current_user["id"],),
        )
        conn.commit()
    finally:
        conn.close()

    return {"updated_count": cursor.rowcount}


# Marks one of the logged-in user's notifications as read (is_read = 1).
# Scoping the UPDATE by both id and user_id prevents users from modifying someone else's notifications.
@app.post("/notifications/{notification_id}/read")
def mark_notification_read(
    notification_id: int,
    current_user: dict = Depends(get_current_user),
):
    conn = database.get_connection()
    try:
        cursor = conn.execute(
            "UPDATE notifications SET is_read = 1 WHERE id = ? AND user_id = ?",
            (notification_id, current_user["id"]),
        )
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Notification not found")
        conn.commit()
    finally:
        conn.close()

    return {"id": notification_id, "is_read": 1}


# Lightweight sync fingerprint for live auto-refresh polling.
# Returns notification counters, group count, and (when group_id is provided and the caller
# belongs to it) a compact signature covering expenses, splits, settlements, and members so
# additions, deletions, joins, and edits (via replaced splits/totals/timestamps) all trigger a refresh.
@app.get("/sync-state")
def get_sync_state(
    group_id: int | None = None,
    current_user: dict = Depends(get_current_user),
):
    user_id = current_user["id"]
    conn = database.get_connection()
    try:
        if group_id is None:
            user_stats = conn.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM notifications WHERE user_id = ? AND is_read = 0) AS unread_count,
                    (SELECT COALESCE(MAX(id), 0) FROM notifications WHERE user_id = ?) AS latest_notification_id,
                    (SELECT COUNT(*) FROM members WHERE user_id = ?) AS group_count,
                    0 AS is_member
                """,
                (user_id, user_id, user_id),
            ).fetchone()
        else:
            user_stats = conn.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM notifications WHERE user_id = ? AND is_read = 0) AS unread_count,
                    (SELECT COALESCE(MAX(id), 0) FROM notifications WHERE user_id = ?) AS latest_notification_id,
                    (SELECT COUNT(*) FROM members WHERE user_id = ?) AS group_count,
                    (SELECT COUNT(*) FROM members WHERE group_id = ? AND user_id = ?) AS is_member
                """,
                (user_id, user_id, user_id, group_id, user_id),
            ).fetchone()

        group_signature = None
        if group_id is not None and user_stats["is_member"]:
            sig = conn.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM expenses WHERE group_id = ?) AS exp_count,
                    (SELECT COALESCE(MAX(id), 0) FROM expenses WHERE group_id = ?) AS exp_max_id,
                    (SELECT COALESCE(ROUND(SUM(amount_rupees), 2), 0) FROM expenses WHERE group_id = ?) AS exp_total,
                    (SELECT COALESCE(MAX(created_at), '') FROM expenses WHERE group_id = ?) AS exp_max_created,
                    (SELECT COALESCE(SUM(LENGTH(COALESCE(description, ''))), 0) FROM expenses WHERE group_id = ?) AS exp_desc_len,
                    (SELECT COUNT(*) FROM expense_splits AS es JOIN expenses AS e ON es.expense_id = e.id WHERE e.group_id = ?) AS split_count,
                    (SELECT COALESCE(MAX(es.id), 0) FROM expense_splits AS es JOIN expenses AS e ON es.expense_id = e.id WHERE e.group_id = ?) AS split_max_id,
                    (SELECT COALESCE(ROUND(SUM(es.amount_rupees), 2), 0) FROM expense_splits AS es JOIN expenses AS e ON es.expense_id = e.id WHERE e.group_id = ?) AS split_total,
                    (SELECT COUNT(*) FROM settlements WHERE group_id = ?) AS set_count,
                    (SELECT COALESCE(MAX(id), 0) FROM settlements WHERE group_id = ?) AS set_max_id,
                    (SELECT COALESCE(ROUND(SUM(amount_rupees), 2), 0) FROM settlements WHERE group_id = ?) AS set_total,
                    (SELECT COUNT(*) FROM members WHERE group_id = ?) AS mem_count,
                    (SELECT COALESCE(MAX(id), 0) FROM members WHERE group_id = ?) AS mem_max_id
                """,
                (
                    group_id,
                    group_id,
                    group_id,
                    group_id,
                    group_id,
                    group_id,
                    group_id,
                    group_id,
                    group_id,
                    group_id,
                    group_id,
                    group_id,
                    group_id,
                ),
            ).fetchone()
            group_signature = (
                f"e:{sig['exp_count']}:{sig['exp_max_id']}:{float(sig['exp_total']):.2f}:{sig['exp_max_created']}:{sig['exp_desc_len']}"
                f"|sp:{sig['split_count']}:{sig['split_max_id']}:{float(sig['split_total']):.2f}"
                f"|s:{sig['set_count']}:{sig['set_max_id']}:{float(sig['set_total']):.2f}"
                f"|m:{sig['mem_count']}:{sig['mem_max_id']}"
            )
    finally:
        conn.close()

    return {
        "unread_count": user_stats["unread_count"],
        "latest_notification_id": user_stats["latest_notification_id"],
        "group_count": user_stats["group_count"],
        "group_signature": group_signature,
    }
