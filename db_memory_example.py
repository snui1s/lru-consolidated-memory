"""
db_memory_example.py — SQLite persistence with hybrid (recency + semantic) memory retrieval.
"""

import sqlite3
import os
import math
from datetime import datetime

from embedding_utils import (
    embed_passage,
    embed_passages_batch,
    embed_query,
    cosine_similarity,
    vector_to_json,
    vector_from_json,
)

# DB lives next to this script
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_data.db")


# ── connection ────────────────────────────────────────────────────

def get_connection():
    """Open a connection with FK enforcement, WAL mode, and Row access by column name."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


# ── schema / migrations ──────────────────────────────────────────

def init_db():
    """Create tables if they don't exist. Safe to call on every startup."""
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
            embedding TEXT,
            source_session_id INTEGER,
            extracted_at TEXT NOT NULL,
            last_used_at TEXT NOT NULL,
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

    cur.execute("""
        CREATE TABLE IF NOT EXISTS memory_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_fact_id INTEGER,
            fact_text TEXT NOT NULL,
            embedding TEXT,
            action TEXT NOT NULL,
            replaced_by_text TEXT,
            archived_at TEXT NOT NULL
        )
    """)

    cur.execute("CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_archived_session ON archived_messages(session_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_memory_history_action ON memory_history(action)")

    # --- Migrations for existing DBs ---
    cur.execute("PRAGMA table_info(messages)")
    msg_cols = {r["name"] for r in cur.fetchall()}
    if "tool_calls_json" not in msg_cols:
        cur.execute("ALTER TABLE messages ADD COLUMN tool_calls_json TEXT")

    cur.execute("PRAGMA table_info(sessions)")
    ses_cols = {r["name"] for r in cur.fetchall()}
    if "archived_count" not in ses_cols:
        cur.execute("ALTER TABLE sessions ADD COLUMN archived_count INTEGER DEFAULT 0")
    if "last_summary" not in ses_cols:
        cur.execute("ALTER TABLE sessions ADD COLUMN last_summary TEXT")

    cur.execute("PRAGMA table_info(memory)")
    mem_cols = {r["name"] for r in cur.fetchall()}
    if "last_used_at" not in mem_cols:
        cur.execute("ALTER TABLE memory ADD COLUMN last_used_at TEXT")
        cur.execute("UPDATE memory SET last_used_at = extracted_at WHERE last_used_at IS NULL")
    if "embedding" not in mem_cols:
        cur.execute("ALTER TABLE memory ADD COLUMN embedding TEXT")

    conn.commit()
    conn.close()


# ── session helpers ───────────────────────────────────────────────

def _ensure_session(cur, session_id):
    """Insert a session row if it doesn't already exist (avoids FK violations)."""
    now = datetime.now().isoformat()
    cur.execute(
        "INSERT OR IGNORE INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
        (session_id, f"Session #{session_id}", now, now),
    )


def archive_messages(session_id, messages):
    """Archive raw conversation messages."""
    if not messages or not session_id:
        return
    now = datetime.now().isoformat()
    conn = get_connection()
    cur = conn.cursor()
    _ensure_session(cur, session_id)
    cur.executemany(
        "INSERT OR IGNORE INTO archived_messages (session_id, role, content, archived_at) VALUES (?, ?, ?, ?)",
        [(session_id, m.get("role", "user"), m.get("content", ""), now) for m in messages],
    )
    conn.commit()
    conn.close()


def get_compaction_state(session_id):
    """Return (archived_count, last_summary) for a session."""
    if not session_id:
        return 0, ""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT archived_count, last_summary FROM sessions WHERE id = ?", (session_id,))
    row = cur.fetchone()
    conn.close()
    if row:
        return row["archived_count"] or 0, row["last_summary"] or ""
    return 0, ""


def update_compaction_state(session_id, archived_count, last_summary):
    """Update compaction watermark columns on a session."""
    if not session_id:
        return
    now = datetime.now().isoformat()
    conn = get_connection()
    cur = conn.cursor()
    _ensure_session(cur, session_id)
    cur.execute(
        "UPDATE sessions SET archived_count = ?, last_summary = ?, updated_at = ? WHERE id = ?",
        (archived_count, last_summary, now, session_id),
    )
    conn.commit()
    conn.close()


# ── long-term memory ─────────────────────────────────────────────

def get_all_fact_texts():
    """Fetch all existing fact texts from memory table."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT fact_text FROM memory")
    rows = cur.fetchall()
    conn.close()
    return [row["fact_text"] for row in rows]


def delete_fact_by_text(fact_text, replaced_by_text=None):
    """Archive a fact to memory_history before deleting (Soft Delete / Audit Trail)."""
    now = datetime.now().isoformat()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, fact_text, embedding FROM memory WHERE fact_text = ?", (fact_text,))
    rows = cur.fetchall()
    for row in rows:
        cur.execute(
            "INSERT INTO memory_history (original_fact_id, fact_text, embedding, action, replaced_by_text, archived_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (row["id"], row["fact_text"], row["embedding"], "SUPERSEDED", replaced_by_text, now),
        )
    cur.execute("DELETE FROM memory WHERE fact_text = ?", (fact_text,))
    conn.commit()
    conn.close()


def save_memory_fact(fact_text, source_session_id=None):
    """Store one long-term fact, embedding it at write time."""
    now = datetime.now().isoformat()
    vec = embed_passage(fact_text)
    conn = get_connection()
    cur = conn.cursor()
    if source_session_id is not None:
        _ensure_session(cur, source_session_id)
    cur.execute(
        "INSERT INTO memory (fact_text, embedding, source_session_id, extracted_at, last_used_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (fact_text, vector_to_json(vec), source_session_id, now, now),
    )
    conn.commit()
    conn.close()


# ── hybrid retrieval ──────────────────────────────────────────────

MEMORY_FACT_LIMIT = 30
ALPHA_RECENCY = 0.3
BETA_SIMILARITY = 0.7
RECENCY_HALF_LIFE_HOURS = 24


def _recency_score(last_used_iso, now):
    try:
        last_used = datetime.fromisoformat(last_used_iso)
        hours_ago = max((now - last_used).total_seconds() / 3600, 0)
        return math.exp(-hours_ago / RECENCY_HALF_LIFE_HOURS)
    except Exception:
        return 0.5


def load_relevant_memory(current_message, limit=MEMORY_FACT_LIMIT,
                         alpha=ALPHA_RECENCY, beta=BETA_SIMILARITY):
    """
    Hybrid retrieval: score = alpha * recency + beta * cosine_similarity.
    Only the selected top-N facts get their last_used_at refreshed.
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, fact_text, embedding, last_used_at FROM memory WHERE embedding IS NOT NULL")
    rows = cur.fetchall()

    if not rows:
        conn.close()
        return []

    query_vec = embed_query(current_message)
    now = datetime.now()

    scored = []
    for row in rows:
        fact_vec = vector_from_json(row["embedding"])
        sim = cosine_similarity(query_vec, fact_vec)
        rec = _recency_score(row["last_used_at"], now)
        scored.append((alpha * rec + beta * sim, row))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:limit]

    now_iso = now.isoformat()
    cur.executemany(
        "UPDATE memory SET last_used_at = ? WHERE id = ?",
        [(now_iso, item[1]["id"]) for item in top],
    )
    conn.commit()
    conn.close()
    return [item[1]["fact_text"] for item in top]


def load_all_memory(limit=MEMORY_FACT_LIMIT):
    """Backward-compat fallback: top N by last_used_at (no semantic scoring)."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, fact_text FROM memory ORDER BY last_used_at DESC LIMIT ?", (limit,))
    rows = cur.fetchall()

    if rows:
        now = datetime.now().isoformat()
        cur.executemany(
            "UPDATE memory SET last_used_at = ? WHERE id = ?",
            [(now, r["id"]) for r in rows],
        )
        conn.commit()

    conn.close()
    return [r["fact_text"] for r in rows]


def count_memory():
    """Total number of long-term facts in the DB."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) AS cnt FROM memory")
    cnt = cur.fetchone()["cnt"]
    conn.close()
    return cnt


def replace_all_memory(new_facts, min_retention_ratio=0.5):
    """
    Safely swap all facts with a consolidated set.
    1. Safety Guardrail: Rejects replacement if new facts drop by >50% unexpectedly to prevent LLM hallucination loss.
    2. Audit Trail: Archives all old facts to `memory_history` before deletion.
    """
    if not new_facts:
        print("  [Safety Alert]: Consolidation proposed empty facts list. Aborting replace_all_memory.")
        return False

    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, fact_text, embedding FROM memory")
    old_rows = cur.fetchall()

    # Safety Guardrail: If old memory had >5 facts, ensure LLM doesn't wipe out >50% in one go
    if len(old_rows) >= 5 and len(new_facts) < (len(old_rows) * min_retention_ratio):
        print(f"  [Safety Alert]: Consolidation dropped facts from {len(old_rows)} to {len(new_facts)} (>50% drop). Aborting to prevent hallucination loss.")
        conn.close()
        return False

    now = datetime.now().isoformat()
    # 1. Audit Log: Archive all old facts before deleting
    for r in old_rows:
        cur.execute(
            "INSERT INTO memory_history (original_fact_id, fact_text, embedding, action, replaced_by_text, archived_at) "
            "VALUES (?, ?, ?, ?, NULL, ?)",
            (r["id"], r["fact_text"], r["embedding"], "CONSOLIDATED_ARCHIVED", now),
        )

    # 2. Re-embed and insert new consolidated facts
    vectors = embed_passages_batch(new_facts)
    cur.execute("DELETE FROM memory")
    cur.executemany(
        "INSERT INTO memory (fact_text, embedding, source_session_id, extracted_at, last_used_at) "
        "VALUES (?, ?, NULL, ?, ?)",
        [(f, vector_to_json(v), now, now) for f, v in zip(new_facts, vectors)],
    )
    conn.commit()
    conn.close()
    return True
