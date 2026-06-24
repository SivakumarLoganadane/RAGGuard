"""SQLite-backed persistence for documents, chunks (with embeddings), and
conversation history, so RAGGuard survives app restarts."""

import sqlite3
import json
import pickle
from pathlib import Path
from contextlib import contextmanager

DB_PATH = Path("ragguard.db")


@contextmanager
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                doc_name TEXT NOT NULL,
                chunk_idx INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding BLOB NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                status TEXT NOT NULL,
                answer TEXT,
                citations TEXT,
                verdicts TEXT,
                confidence REAL,
                risk TEXT,
                error_msg TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)


# ---------- Documents & chunks ----------

def save_document(doc_id: str, name: str, chunk_count: int, is_active: bool = True):
    with get_connection() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO documents (doc_id, name, chunk_count, is_active) VALUES (?, ?, ?, ?)",
            (doc_id, name, chunk_count, int(is_active)),
        )


def save_chunks(doc_id: str, doc_name: str, chunks: list[str], embeddings) -> None:
    with get_connection() as conn:
        for idx, (text, emb) in enumerate(zip(chunks, embeddings)):
            conn.execute(
                "INSERT INTO chunks (doc_id, doc_name, chunk_idx, text, embedding) VALUES (?, ?, ?, ?, ?)",
                (doc_id, doc_name, idx, text, pickle.dumps(emb)),
            )


def load_all_documents() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM documents").fetchall()
        return [dict(r) for r in rows]


def load_all_chunks() -> list[dict]:
    """Returns chunk metadata + embeddings for rebuilding the in-memory FAISS index on startup."""
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM chunks").fetchall()
        results = []
        for r in rows:
            results.append({
                "doc_id": r["doc_id"],
                "doc_name": r["doc_name"],
                "chunk_idx": r["chunk_idx"],
                "text": r["text"],
                "embedding": pickle.loads(r["embedding"]),
            })
        return results


def update_doc_active(doc_id: str, is_active: bool):
    with get_connection() as conn:
        conn.execute("UPDATE documents SET is_active = ? WHERE doc_id = ?", (int(is_active), doc_id))


def delete_document(doc_id: str):
    with get_connection() as conn:
        conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))


# ---------- History ----------

def save_history_entry(entry: dict):
    with get_connection() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO history
               (id, question, status, answer, citations, verdicts, confidence, risk, error_msg)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                entry["id"],
                entry["question"],
                entry["status"],
                entry.get("answer"),
                json.dumps(entry.get("citations")) if entry.get("citations") else None,
                json.dumps(entry.get("verdicts")) if entry.get("verdicts") else None,
                entry.get("confidence"),
                entry.get("risk"),
                entry.get("error_msg"),
            ),
        )


def load_all_history() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM history ORDER BY created_at ASC").fetchall()
        results = []
        for r in rows:
            entry = dict(r)
            if entry.get("citations"):
                entry["citations"] = json.loads(entry["citations"])
            if entry.get("verdicts"):
                entry["verdicts"] = json.loads(entry["verdicts"])
            results.append(entry)
        return results


def delete_history_entry(entry_id: str):
    with get_connection() as conn:
        conn.execute("DELETE FROM history WHERE id = ?", (entry_id,))


def clear_history():
    with get_connection() as conn:
        conn.execute("DELETE FROM history")


# ---------- Settings (e.g. theme preference) ----------

def save_setting(key: str, value: str):
    with get_connection() as conn:
        conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value))


def load_setting(key: str, default=None):
    with get_connection() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default