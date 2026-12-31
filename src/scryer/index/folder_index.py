"""folder_index.py - Generalized Head-of-Folder Shared Index with Cross-Process File Locking."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from scryer.contracts import ScryerExtractionOptions
from scryer.extractor import ScryerExtractor


class FolderLockTimeoutError(TimeoutError):
    """Raised when the cooperative head-of-folder lock cannot be acquired within timeout."""


class FolderLock:
    """Cross-process cooperative file lock for shared folder SQLite indexes."""

    def __init__(self, lock_file_path: Path, timeout_sec: float = 5.0) -> None:
        self.lock_file_path = lock_file_path
        self.timeout_sec = timeout_sec
        self._fd: Optional[int] = None
        self._locked = False

    def acquire(self) -> None:
        self.lock_file_path.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        while True:
            try:
                self._fd = os.open(str(self.lock_file_path), os.O_CREAT | os.O_RDWR)
                if sys.platform == "win32":
                    import msvcrt

                    msvcrt.locking(self._fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._locked = True
                return
            except (OSError, IOError, BlockingIOError):
                if self._fd is not None:
                    try:
                        os.close(self._fd)
                    except Exception:
                        pass
                    self._fd = None
                if (time.time() - start) >= self.timeout_sec:
                    raise FolderLockTimeoutError(
                        f"Timed out acquiring folder lock '{self.lock_file_path}' after {self.timeout_sec}s."
                    )
                time.sleep(0.1)

    def release(self) -> None:
        if self._locked and self._fd is not None:
            try:
                if sys.platform == "win32":
                    import msvcrt

                    msvcrt.locking(self._fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(self._fd, fcntl.LOCK_UN)
            except Exception:
                pass
            finally:
                try:
                    os.close(self._fd)
                except Exception:
                    pass
                self._fd = None
                self._locked = False

    def __enter__(self) -> FolderLock:
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


FOLDER_INDEX_DDL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS folder_files (
    rel_path TEXT PRIMARY KEY,
    mtime_ns INTEGER NOT NULL,
    size_bytes INTEGER NOT NULL,
    sha256_hash TEXT NOT NULL,
    last_indexed_utc TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS folder_fts USING fts5(
    rel_path UNINDEXED,
    content,
    tokenize='porter unicode61 remove_diacritics 2'
);
"""


class HeadOfFolderIndex:
    """Manages an on-disk SQLite FTS5 index placed inside a folder (default ``<folder>/.scryer/``).

    Host apps such as OldRAG can pass ``index_dir_name=".oldrag"`` for backwards compatibility.
    """

    DEFAULT_INDEX_DIR_NAME = ".scryer"
    DB_NAME = "index.db"
    LOCK_NAME = "index.lock"

    def __init__(
        self,
        folder_root: str | Path,
        *,
        index_dir_name: str = DEFAULT_INDEX_DIR_NAME,
        extractor: Optional[ScryerExtractor] = None,
    ) -> None:
        self.folder_root = Path(folder_root).resolve()
        self.index_dir_name = index_dir_name
        self.index_dir = self.folder_root / index_dir_name
        self.db_path = self.index_dir / self.DB_NAME
        self.lock_path = self.index_dir / self.LOCK_NAME
        self.extractor = extractor or ScryerExtractor()
        self._ensure_init()

    def _ensure_init(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        if not self.db_path.exists():
            with self.lock(timeout_sec=5.0):
                conn = self._get_connection()
                try:
                    conn.executescript(FOLDER_INDEX_DDL)
                    now = datetime.now(timezone.utc).isoformat()
                    conn.execute(
                        "INSERT OR IGNORE INTO schema_version (version, applied_at_utc) VALUES (1, ?)",
                        (now,),
                    )
                    conn.commit()
                finally:
                    conn.close()

    def lock(self, timeout_sec: float = 5.0) -> FolderLock:
        return FolderLock(self.lock_path, timeout_sec=timeout_sec)

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        conn.row_factory = sqlite3.Row
        return conn

    def get_status(self) -> Dict[str, Any]:
        if not self.db_path.exists():
            return {"exists": False, "file_count": 0, "index_dir": str(self.index_dir)}
        conn = self._get_connection()
        try:
            count = conn.execute("SELECT COUNT(*) FROM folder_files").fetchone()[0]
            return {"exists": True, "file_count": int(count), "index_dir": str(self.index_dir)}
        finally:
            conn.close()

    def index_folder(self, *, recursive: bool = True, timeout_sec: float = 10.0) -> Dict[str, int]:
        """Incrementally index supported files using Scryer Phase 1 deterministic extraction."""
        indexed = 0
        skipped = 0
        removed = 0
        iterator = self.folder_root.rglob("*") if recursive else self.folder_root.glob("*")
        opts = ScryerExtractionOptions(enable_phase2=False)

        with self.lock(timeout_sec=timeout_sec):
            conn = self._get_connection()
            try:
                existing = {
                    row["rel_path"]: (row["mtime_ns"], row["size_bytes"], row["sha256_hash"])
                    for row in conn.execute("SELECT * FROM folder_files").fetchall()
                }
                seen: set[str] = set()
                now = datetime.now(timezone.utc).isoformat()

                with conn:
                    for path in iterator:
                        if not path.is_file():
                            continue
                        if self.index_dir_name in path.parts:
                            continue
                        if not self.extractor.parser_registry.can_parse(path.name):
                            continue
                        rel = str(path.relative_to(self.folder_root))
                        seen.add(rel)
                        stat = path.stat()
                        prev = existing.get(rel)
                        if prev and prev[0] == stat.st_mtime_ns and prev[1] == stat.st_size:
                            skipped += 1
                            continue

                        raw_bytes = path.read_bytes()
                        sha = hashlib.sha256(raw_bytes).hexdigest()
                        res = self.extractor.extract(raw_bytes, options=opts, filename=path.name)
                        conn.execute("DELETE FROM folder_fts WHERE rel_path = ?", (rel,))
                        if res.raw_text.strip():
                            conn.execute(
                                "INSERT INTO folder_fts (rel_path, content) VALUES (?, ?)",
                                (rel, res.raw_text),
                            )
                        conn.execute(
                            """
                            INSERT INTO folder_files (rel_path, mtime_ns, size_bytes, sha256_hash, last_indexed_utc)
                            VALUES (?, ?, ?, ?, ?)
                            ON CONFLICT(rel_path) DO UPDATE SET
                                mtime_ns = excluded.mtime_ns,
                                size_bytes = excluded.size_bytes,
                                sha256_hash = excluded.sha256_hash,
                                last_indexed_utc = excluded.last_indexed_utc
                            """,
                            (rel, stat.st_mtime_ns, stat.st_size, sha, now),
                        )
                        indexed += 1

                    stale = set(existing.keys()) - seen
                    for rel in stale:
                        conn.execute("DELETE FROM folder_fts WHERE rel_path = ?", (rel,))
                        conn.execute("DELETE FROM folder_files WHERE rel_path = ?", (rel,))
                        removed += 1
            finally:
                conn.close()

        return {"indexed": indexed, "skipped": skipped, "removed": removed}

    def search(self, query_text: str, limit: int = 20) -> List[Dict[str, Any]]:
        if not self.db_path.exists() or not query_text.strip():
            return []
        from scryer.index.lexical import escape_fts5_query

        fts_q = escape_fts5_query(query_text)
        if fts_q == '""':
            return []
        conn = self._get_connection()
        try:
            rows = conn.execute(
                """
                SELECT rel_path,
                       bm25(folder_fts) as score,
                       snippet(folder_fts, 1, '<mark>', '</mark>', '...', 24) as snippet
                FROM folder_fts
                WHERE folder_fts MATCH ?
                ORDER BY score ASC
                LIMIT ?
                """,
                (fts_q, limit),
            ).fetchall()
            return [dict(r) for r in rows]
        except Exception:
            return []
        finally:
            conn.close()
