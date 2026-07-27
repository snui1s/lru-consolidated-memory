"""
db_memory_example.py - Full implementation of SQLite Persistence & LRU Memory Capping.
"""

import sqlite3
import os
from datetime import datetime

# Resolved to always place agent_data.db at the project root directory
DB_PATH = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agent_data.db"))


def get_connection():
    """Open a connection with foreign keys enforced and Row access by column name."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    """Create tables if they don't exist yet. Safe to call every startup."""
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            tool_call_id TEXT,
            tool_name TEXT,
            tool_calls_json TEXT,
            timestamp TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fact_text TEXT NOT NULL,
            source_session_id INTEGER,
            extracted_at TEXT NOT NULL,
            FOREIGN KEY (source_session_id) REFERENCES sessions(id) ON DELETE SET NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS archived_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            archived_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
            UNIQUE(session_id, role, content)
        )
    """)

    # Speeds up "load all messages for session X ordered by time"
    cur.execute("CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_archived_session ON archived_messages(session_id)")

    # --- Migration: add tool_calls_json column to existing databases ---
    cur.execute("PRAGMA table_info(messages)")
    existing_columns = {row["name"] for row in cur.fetchall()}
    if "tool_calls_json" not in existing_columns:
        cur.execute("ALTER TABLE messages ADD COLUMN tool_calls_json TEXT")

    # --- Migration: add compaction watermark columns to sessions ---
    cur.execute("PRAGMA table_info(sessions)")
    session_columns = {row["name"] for row in cur.fetchall()}
    if "archived_count" not in session_columns:
        cur.execute("ALTER TABLE sessions ADD COLUMN archived_count INTEGER DEFAULT 0")
    if "last_summary" not in session_columns:
        cur.execute("ALTER TABLE sessions ADD COLUMN last_summary TEXT")

    # --- Migration: add LRU tracking column to memory ---
    cur.execute("PRAGMA table_info(memory)")
    memory_columns = {row["name"] for row in cur.fetchall()}
    if "last_used_at" not in memory_columns:
        cur.execute("ALTER TABLE memory ADD COLUMN last_used_at TEXT")
        # Back-fill existing rows so they sort sensibly from day one
        cur.execute("UPDATE memory SET last_used_at = extracted_at WHERE last_used_at IS NULL")

    conn.commit()
    conn.close()


# --- Long-term memory ---

def fact_exists(fact_text, similarity_threshold=0.85):
    """Check if a near-duplicate fact already exists in memory, to avoid
    saving the same fact over and over."""
    import difflib
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT fact_text FROM memory")
    existing = [row["fact_text"] for row in cur.fetchall()]
    conn.close()

    for old_fact in existing:
        ratio = difflib.SequenceMatcher(None, fact_text.lower(), old_fact.lower()).ratio()
        if ratio >= similarity_threshold:
            return True
    return False


def save_memory_fact(fact_text, source_session_id=None):
    """Store one extracted long-term fact."""
    now = datetime.now().isoformat()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO memory (fact_text, source_session_id, extracted_at, last_used_at) VALUES (?, ?, ?, ?)",
        (fact_text, source_session_id, now, now)
    )
    conn.commit()
    conn.close()


MEMORY_FACT_LIMIT = 30  # max facts injected into the system prompt


def load_all_memory(limit=MEMORY_FACT_LIMIT):
    """Load the most recently-used long-term facts, capped at *limit*.

    Each loaded fact gets its ``last_used_at`` timestamp refreshed so that
    actively-relevant facts stay in the hot set while stale ones naturally
    fall off (LRU eviction).  Facts are never deleted - they remain in the
    DB for potential future retrieval or consolidation."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, fact_text FROM memory ORDER BY last_used_at DESC LIMIT ?",
        (limit,)
    )
    rows = cur.fetchall()

    # Refresh last_used_at so frequently-needed facts stay hot
    if rows:
        now = datetime.now().isoformat()
        cur.executemany(
            "UPDATE memory SET last_used_at = ? WHERE id = ?",
            [(now, row["id"]) for row in rows]
        )
        conn.commit()

    conn.close()
    return [row["fact_text"] for row in rows]


def count_memory():
    """Return the total number of long-term facts stored."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) AS cnt FROM memory")
    count = cur.fetchone()["cnt"]
    conn.close()
    return count


def replace_all_memory(new_facts):
    """Atomically replace every fact with a consolidated set.

    Used by the consolidation routine to swap N stale/redundant facts
    with a smaller, LLM-merged set in a single transaction."""
    now = datetime.now().isoformat()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM memory")
    cur.executemany(
        "INSERT INTO memory (fact_text, source_session_id, extracted_at, last_used_at) VALUES (?, NULL, ?, ?)",
        [(fact, now, now) for fact in new_facts]
    )
    conn.commit()
    conn.close()
