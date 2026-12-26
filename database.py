# This file handles all setup and connection logic for the SQLite database.
# It gives the rest of the app a helper to open properly configured connections
# and creates the tables needed to track users, groups, members, expenses, and splits.

# Import Python's built-in SQLite library and define the database file path
# in one place so every connection points to the same file.
import sqlite3

DB_NAME = 'expenses.db'


# Opens and configures a new SQLite connection for each operation.
# Foreign key enforcement is enabled per connection because SQLite turns it off by default.
def get_connection():
    conn = sqlite3.connect(DB_NAME)
    # row_factory lets us access query results by column name (like a dict) instead of numeric index
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


# Creates all database tables if they do not already exist and commits the schema.
# Using try/finally guarantees the connection is closed even if an error occurs,
# and IF NOT EXISTS lets this run safely every time the app starts.
def init_db():
    conn = get_connection()
    try:
        conn.execute(
            """
            -- Stores user accounts; username is UNIQUE COLLATE NOCASE to prevent duplicates differing only by case,
            -- password_hash holds a hashed password (never plaintext), token_version enables stateless logout/revocation
            -- without a growing blocklist table, and timestamps track signup and activity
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

        # Safely migrate existing expenses.db files that were created before token_version existed.
        # Using ALTER TABLE preserves all existing users, groups, and ledger data instead of dropping tables.
        user_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(users)").fetchall()
        }
        if "token_version" not in user_columns:
            conn.execute(
                "ALTER TABLE users ADD COLUMN token_version INTEGER NOT NULL DEFAULT 1"
            )

        conn.executescript(
            """
            -- Stores expense-splitting groups; name is UNIQUE COLLATE NOCASE so group name + join_code_hash uniquely
            -- identifies a group without storing join codes in plaintext
            CREATE TABLE IF NOT EXISTS groups (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                join_code_hash TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );

            -- Stores memberships linking users to groups; UNIQUE(group_id, user_id) prevents the same user from
            -- joining a group twice while still allowing them to belong to multiple different groups
            CREATE TABLE IF NOT EXISTS members (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                group_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                UNIQUE(group_id, user_id),
                -- ON DELETE CASCADE automatically deletes child rows when the referenced parent row is deleted
                FOREIGN KEY (group_id) REFERENCES groups(id) ON DELETE CASCADE,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            -- Stores individual expenses linked to a group and the member who paid; REAL stores rupee values with decimals (e.g., 133.34)
            CREATE TABLE IF NOT EXISTS expenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                group_id INTEGER NOT NULL,
                paid_by INTEGER NOT NULL,
                amount_rupees REAL NOT NULL,
                description TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (group_id) REFERENCES groups(id) ON DELETE CASCADE,
                FOREIGN KEY (paid_by) REFERENCES members(id)
            );

            -- Stores how each expense is divided among members; REAL stores each participant's share in rupees with decimals (e.g., 66.67)
            CREATE TABLE IF NOT EXISTS expense_splits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                expense_id INTEGER NOT NULL,
                member_id INTEGER NOT NULL,
                amount_rupees REAL NOT NULL,
                FOREIGN KEY (expense_id) REFERENCES expenses(id) ON DELETE CASCADE,
                FOREIGN KEY (member_id) REFERENCES members(id)
            );

            -- Stores recorded repayments between members separately from expenses so paying off a debt
            -- does not inflate the group's total spending or confuse repayments with new shared costs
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
            );

            -- Stores per-user alerts (optionally tied to a group); SQLite has no native boolean type,
            -- so is_read uses integers where 0 means unread and 1 means read
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                group_id INTEGER,
                message TEXT NOT NULL,
                is_read INTEGER NOT NULL DEFAULT 0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (group_id) REFERENCES groups(id) ON DELETE CASCADE
            );
            """
        )
        conn.commit()
    finally:
        conn.close()
