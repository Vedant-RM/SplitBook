# This file defines the FastAPI web server and all HTTP endpoints for the expense splitter.
# It initializes the database on startup, validates incoming request bodies, and translates
# between JSON API requests and SQLite queries using helpers from database.py.

# Import standard library tools, FastAPI framework components, Pydantic validation helpers,
# and our local database module so the API routes can handle requests and talk to SQLite.
import heapq
import sqlite3
from contextlib import asynccontextmanager
from typing import List, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, field_validator

import auth
import database


# Runs startup logic when the server boots and handles teardown when it shuts down.
# Calling init_db() before yield ensures the required tables exist before any request is handled,
# and running cleanup_inactive_users purges accounts idle for over 365 days on startup.
@asynccontextmanager
async def lifespan(app: FastAPI):
    database.init_db()
    conn = database.get_connection()
    try:
        auth.cleanup_inactive_users(conn)
    finally:
        conn.close()
    yield


# Create the FastAPI application and attach the lifespan hook so startup runs automatically.
app = FastAPI(lifespan=lifespan)


# Defines and validates the JSON body for signup and login requests.
# Strips surrounding whitespace from username while preserving password exactly,
# rejecting empty usernames and passwords shorter than 6 characters before hitting the database.
class AuthRequest(BaseModel):
    username: str
    password: str = Field(min_length=6)

    @field_validator("username")
    @classmethod
    def username_must_not_be_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("username must not be empty")
        return cleaned


# Creates a new user account with a salted password hash and returns HTTP 201 with an auth token.
# Catches IntegrityError from the UNIQUE COLLATE NOCASE username constraint to return a clear HTTP 409.
@app.post("/auth/signup", status_code=201)
def signup(payload: AuthRequest):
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
        "token": auth.create_token(user_id),
    }


# Authenticates an existing user, refreshes last_active_at, and returns a signed token.
# Purges 365-day inactive accounts first and returns a generic 401 message on failure
# so attackers cannot tell whether the username or the password was wrong.
@app.post("/auth/login")
def login(payload: AuthRequest):
    conn = database.get_connection()
    try:
        auth.cleanup_inactive_users(conn)

        user = conn.execute(
            "SELECT id, username, password_hash FROM users WHERE username = ?",
            (payload.username,),
        ).fetchone()
        if user is None or not auth.verify_password(payload.password, user["password_hash"]):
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
        "token": auth.create_token(user["id"]),
    }


# Define FastAPI's HTTP Bearer scheme so Swagger UI shows an Authorize button
# and routes can automatically extract tokens from the "Authorization: Bearer <token>" header.
security = HTTPBearer()


# Shared auth dependency passed into protected routes via Depends(get_current_user).
# Running this check in one reusable function verifies the token, confirms the user still exists
# (catching accounts purged after 365 days), refreshes last_active_at, and hands the route the user dict.
def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> dict:
    user_id = auth.verify_token(credentials.credentials)
    if user_id is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token",
        )

    conn = database.get_connection()
    try:
        user = conn.execute(
            "SELECT id, username FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        if user is None:
            raise HTTPException(
                status_code=401,
                detail="User not found or account expired",
            )

        conn.execute(
            "UPDATE users SET last_active_at = CURRENT_TIMESTAMP WHERE id = ?",
            (user_id,),
        )
        conn.commit()
        return dict(user)
    finally:
        conn.close()


# Defines and cleans the JSON body for creating a group, stripping whitespace so blank names
# and short join codes (under 4 characters after trimming) are rejected before hitting the database.
# Pydantic validates incoming JSON payloads (types and constraints) before the route runs
class GroupCreate(BaseModel):
    name: str
    join_code: str

    @field_validator("name")
    @classmethod
    def name_must_not_be_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("name must not be empty")
        return cleaned

    @field_validator("join_code")
    @classmethod
    def join_code_must_be_long_enough(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 4:
            raise ValueError("join_code must be at least 4 characters")
        return cleaned


# Defines and validates the JSON body for joining an existing group by name and join code.
# Strips whitespace from both fields and rejects empty values before querying SQLite.
class GroupJoin(BaseModel):
    name: str
    join_code: str

    @field_validator("name", "join_code")
    @classmethod
    def field_must_not_be_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("field must not be empty")
        return cleaned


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
def join_group(payload: GroupJoin, current_user: dict = Depends(get_current_user)):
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
# Explicitly selects id, name, and created_at so join_code_hash is never exposed in API responses.
@app.get("/groups")
def list_groups(current_user: dict = Depends(get_current_user)):
    conn = database.get_connection()
    try:
        rows = conn.execute(
            """
            SELECT g.id, g.name, g.created_at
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


# Defines and validates the JSON body for adding a member to a group.
# Like GroupCreate, it trims surrounding whitespace and rejects empty or whitespace-only names.
class MemberCreate(BaseModel):
    name: str

    @field_validator("name")
    @classmethod
    def name_must_not_be_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("name must not be empty")
        return cleaned


# Adds a new member to an existing group and returns HTTP 201 with the created record.
# It checks that the group exists first (404) and catches duplicate-name violations as HTTP 409.
@app.post("/groups/{group_id}/members", status_code=201)
def add_member(group_id: int, member: MemberCreate):
    conn = database.get_connection()
    try:
        group = conn.execute(
            "SELECT id FROM groups WHERE id = ?",
            (group_id,),
        ).fetchone()
        if group is None:
            raise HTTPException(status_code=404, detail="Group not found")

        try:
            cursor = conn.execute(
                "INSERT INTO members (group_id, name) VALUES (?, ?)",
                (group_id, member.name),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            raise HTTPException(
                status_code=409,
                detail="Member already exists in this group",
            )
        new_id = cursor.lastrowid
    finally:
        conn.close()
    return {"id": new_id, "group_id": group_id, "name": member.name}


# Lists all members belonging to the specified group as JSON-friendly dicts.
# It verifies the group exists first so callers get a clear 404 instead of an empty list for bad IDs.
@app.get("/groups/{group_id}/members")
def list_members(group_id: int):
    conn = database.get_connection()
    try:
        group = conn.execute(
            "SELECT id FROM groups WHERE id = ?",
            (group_id,),
        ).fetchone()
        if group is None:
            raise HTTPException(status_code=404, detail="Group not found")

        rows = conn.execute(
            "SELECT id, group_id, name FROM members WHERE group_id = ? ORDER BY id ASC",
            (group_id,),
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]


# Represents a single member's share when an expense uses exact (custom) amounts.
# Field(gt=0) ensures every split is at least 1 paisa so zero or negative shares are rejected up front.
class ExactSplit(BaseModel):
    member_id: int
    amount_paise: int = Field(gt=0)


# Defines and validates the JSON body for recording a new expense in a group.
# Restricting split_type with Literal catches invalid modes early, and the validator
# trims whitespace so blank descriptions are rejected before hitting the database.
class ExpenseCreate(BaseModel):
    paid_by: int
    amount_paise: int = Field(gt=0)
    description: str
    split_type: Literal["equal", "exact"]
    splits: Optional[List[ExactSplit]] = None

    @field_validator("description")
    @classmethod
    def description_must_not_be_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("description must not be empty")
        return cleaned


# Records an expense along with every member's share and returns HTTP 201 with the saved details.
# Validates the group, payer, and split rules before writing anything so invalid requests never leave partial data.
@app.post("/groups/{group_id}/expenses", status_code=201)
def create_expense(group_id: int, expense: ExpenseCreate):
    conn = database.get_connection()
    try:
        # Ensure the target group exists before looking up its members or inserting an expense.
        group = conn.execute(
            "SELECT id FROM groups WHERE id = ?",
            (group_id,),
        ).fetchone()
        if group is None:
            raise HTTPException(status_code=404, detail="Group not found")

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
            # Integer division (//) gives every member the same whole-paisa base share,
            # and remainder (%) hands out leftover paise 1 at a time to the first members
            # (by ascending id) so the splits always add up to the exact expense total.
            base_share = expense.amount_paise // len(member_ids)
            remainder = expense.amount_paise % len(member_ids)
            split_rows = [
                {
                    "member_id": member_id,
                    "amount_paise": base_share + (1 if index < remainder else 0),
                }
                for index, member_id in enumerate(member_ids)
            ]
        else:
            # For exact splits, reject missing/empty lists, duplicate members, outsiders,
            # and totals that don't match amount_paise so the ledger stays balanced.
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

            if sum(s.amount_paise for s in expense.splits) != expense.amount_paise:
                raise HTTPException(
                    status_code=400,
                    detail="Sum of split amounts must equal amount_paise",
                )

            split_rows = [
                {"member_id": s.member_id, "amount_paise": s.amount_paise}
                for s in expense.splits
            ]

        # Insert the expense and all of its split rows in a single transaction, committing once.
        # If any insert fails, rollback undoes the whole operation so we never end up with
        # an expense row missing some or all of its corresponding split rows.
        try:
            cursor = conn.execute(
                "INSERT INTO expenses (group_id, paid_by, amount_paise, description) VALUES (?, ?, ?, ?)",
                (group_id, expense.paid_by, expense.amount_paise, expense.description),
            )
            expense_id = cursor.lastrowid
            conn.executemany(
                "INSERT INTO expense_splits (expense_id, member_id, amount_paise) VALUES (?, ?, ?)",
                [
                    (expense_id, split["member_id"], split["amount_paise"])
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
        "amount_paise": expense.amount_paise,
        "description": expense.description,
        "splits": split_rows,
    }


# Lists all expenses for a group (newest first), including the payer's name and each member's split.
# Returns 404 if the group does not exist so bad group IDs don't masquerade as empty histories.
@app.get("/groups/{group_id}/expenses")
def list_expenses(group_id: int):
    conn = database.get_connection()
    try:
        # Confirm the group exists before running expense and split queries.
        group = conn.execute(
            "SELECT id FROM groups WHERE id = ?",
            (group_id,),
        ).fetchone()
        if group is None:
            raise HTTPException(status_code=404, detail="Group not found")

        # Fetch all expenses for the group along with the payer's name via JOIN, newest first.
        # SQLite stores CURRENT_TIMESTAMP in UTC by default, so we convert created_at to IST (UTC+5:30) at read time.
        expense_rows = conn.execute(
            """
            SELECT
                e.id,
                e.group_id,
                e.paid_by,
                m.name AS paid_by_name,
                e.amount_paise,
                e.description,
                datetime(e.created_at, '+5 hours', '+30 minutes') AS created_at
            FROM expenses AS e
            JOIN members AS m ON e.paid_by = m.id
            WHERE e.group_id = ?
            ORDER BY e.id DESC
            """,
            (group_id,),
        ).fetchall()

        if not expense_rows:
            return []

        # Avoid an N+1 query: instead of running one SELECT per expense in a loop (which gets slow
        # as a group grows), fetch every split for this group's expenses in a single query.
        split_rows = conn.execute(
            """
            SELECT
                s.expense_id,
                s.member_id,
                m.name AS member_name,
                s.amount_paise
            FROM expense_splits AS s
            JOIN expenses AS e ON s.expense_id = e.id
            JOIN members AS m ON s.member_id = m.id
            WHERE e.group_id = ?
            ORDER BY s.id ASC
            """,
            (group_id,),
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
                "amount_paise": row["amount_paise"],
            }
        )

    return [
        {
            "id": row["id"],
            "group_id": row["group_id"],
            "paid_by": row["paid_by"],
            "paid_by_name": row["paid_by_name"],
            "amount_paise": row["amount_paise"],
            "description": row["description"],
            "created_at": row["created_at"],
            "splits": splits_by_expense.get(row["id"], []),
        }
        for row in expense_rows
    ]


# Calculates each member's total paid, total owed, and net balance for a group (ordered by id ASC).
# Extracted as a shared helper so both /balances and /settlements reuse the exact same ledger queries
# without duplicating SQL or risking inconsistent numbers between the two endpoints.
# Balances are computed dynamically from the expense and split tables instead of stored in a separate
# column so they can never drift out of sync with the underlying ledger.
def calculate_group_balances(conn, group_id: int) -> list[dict]:
    # Load all group members ordered by id ASC and seed both tracking dicts at 0
    # so members who haven't paid or split any expense yet are still included.
    member_rows = conn.execute(
        "SELECT id, name FROM members WHERE group_id = ? ORDER BY id ASC",
        (group_id,),
    ).fetchall()
    total_paid_paise = {row["id"]: 0 for row in member_rows}
    total_owed_paise = {row["id"]: 0 for row in member_rows}

    # Aggregate how much each member actually paid in one grouped query on expenses.
    paid_rows = conn.execute(
        """
        SELECT paid_by, SUM(amount_paise) AS total_paid
        FROM expenses
        WHERE group_id = ?
        GROUP BY paid_by
        """,
        (group_id,),
    ).fetchall()
    for row in paid_rows:
        total_paid_paise[row["paid_by"]] = row["total_paid"]

    # Aggregate each member's total share across this group's expenses in one grouped JOIN query.
    owed_rows = conn.execute(
        """
        SELECT es.member_id, SUM(es.amount_paise) AS total_owed
        FROM expense_splits AS es
        JOIN expenses AS e ON es.expense_id = e.id
        WHERE e.group_id = ?
        GROUP BY es.member_id
        """,
        (group_id,),
    ).fetchall()
    for row in owed_rows:
        total_owed_paise[row["member_id"]] = row["total_owed"]

    # Build the response in id ASC order; positive net_balance_paise means owed money, negative means owes money.
    return [
        {
            "member_id": row["id"],
            "member_name": row["name"],
            "total_paid_paise": total_paid_paise[row["id"]],
            "total_owed_paise": total_owed_paise[row["id"]],
            "net_balance_paise": total_paid_paise[row["id"]] - total_owed_paise[row["id"]],
        }
        for row in member_rows
    ]


# Simplifies a group's net balances into a minimal set of suggested transfers using greedy max-matching.
# Python's heapq only implements a min-heap (smallest item popped first), so we negate positive magnitudes
# when pushing to turn both heaps into max-heaps and always match the largest creditor with the largest debtor.
def simplify_debts(balances: list[dict]) -> list[dict]:
    creditors = []
    debtors = []

    for entry in balances:
        net = entry["net_balance_paise"]
        if net > 0:
            heapq.heappush(creditors, (-net, entry["member_id"], entry["member_name"]))
        elif net < 0:
            heapq.heappush(debtors, (-abs(net), entry["member_id"], entry["member_name"]))

    transfers = []

    # Repeatedly settle the largest remaining credit against the largest remaining debt
    # until no unsettled pairs remain, pushing back whichever side still has a non-zero balance.
    while creditors and debtors:
        neg_credit, creditor_id, creditor_name = heapq.heappop(creditors)
        neg_debt, debtor_id, debtor_name = heapq.heappop(debtors)

        credit = -neg_credit
        debt = -neg_debt
        settled = min(credit, debt)

        transfers.append(
            {
                "from_member_id": debtor_id,
                "from_member_name": debtor_name,
                "to_member_id": creditor_id,
                "to_member_name": creditor_name,
                "amount_paise": settled,
            }
        )

        remaining_credit = credit - settled
        remaining_debt = debt - settled
        if remaining_credit > 0:
            heapq.heappush(creditors, (-remaining_credit, creditor_id, creditor_name))
        if remaining_debt > 0:
            heapq.heappush(debtors, (-remaining_debt, debtor_id, debtor_name))

    return transfers


# Returns each member's total paid, total owed, and net balance for a group (ordered by id ASC).
# Verifies the group exists (404) and delegates the SQL aggregation to calculate_group_balances.
@app.get("/groups/{group_id}/balances")
def get_group_balances(group_id: int):
    conn = database.get_connection()
    try:
        # Verify the group exists before aggregating its expenses and splits.
        group = conn.execute(
            "SELECT id FROM groups WHERE id = ?",
            (group_id,),
        ).fetchone()
        if group is None:
            raise HTTPException(status_code=404, detail="Group not found")

        return calculate_group_balances(conn, group_id)
    finally:
        conn.close()


# Returns suggested settlement transfers that bring every member's balance back to zero.
# Verifies the group exists (404), reuses calculate_group_balances, and simplifies the result with heaps.
@app.get("/groups/{group_id}/settlements")
def get_group_settlements(group_id: int):
    conn = database.get_connection()
    try:
        # Verify the group exists before computing balances and settlement transfers.
        group = conn.execute(
            "SELECT id FROM groups WHERE id = ?",
            (group_id,),
        ).fetchone()
        if group is None:
            raise HTTPException(status_code=404, detail="Group not found")

        balances = calculate_group_balances(conn, group_id)
    finally:
        conn.close()

    return simplify_debts(balances)
