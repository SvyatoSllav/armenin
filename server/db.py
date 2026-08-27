"""Store: схема SQLite, миграции и файлы аудио (контракт L4c).

Компонент не содержит бизнес-логики и ни от кого не зависит: движки получают
соединение и выполняют свои запросы сами.

Отличие от текста ТЗ: в таблице `reviews` есть колонки `state` и `step`.
Без них состояние py-fsrs 6.x (фаза обучения и номер шага) не восстанавливается
и интервалы после перезапуска считаются неверно — решение I-04.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS lesson_progress (
  user_id INTEGER NOT NULL DEFAULT 1,
  lesson_id TEXT NOT NULL,
  completed_at TEXT, mistakes INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (user_id, lesson_id)
);

CREATE TABLE IF NOT EXISTS vocab_cards (
  id INTEGER PRIMARY KEY,
  word TEXT NOT NULL UNIQUE, translation TEXT NOT NULL,
  ipa TEXT, example TEXT, audio_ref TEXT,
  lesson_id TEXT, freq_rank INTEGER,
  source TEXT NOT NULL DEFAULT 'lesson'
);

CREATE TABLE IF NOT EXISTS reviews (
  user_id INTEGER NOT NULL DEFAULT 1,
  card_id INTEGER NOT NULL REFERENCES vocab_cards(id),
  due TEXT NOT NULL, stability REAL, difficulty REAL,
  reps INTEGER NOT NULL DEFAULT 0, lapses INTEGER NOT NULL DEFAULT 0,
  last_review TEXT, last_kind TEXT,
  state INTEGER NOT NULL DEFAULT 1, step INTEGER,
  PRIMARY KEY (user_id, card_id)
);
CREATE INDEX IF NOT EXISTS reviews_due ON reviews (user_id, due);

CREATE TABLE IF NOT EXISTS attempts (
  id INTEGER PRIMARY KEY,
  user_id INTEGER NOT NULL DEFAULT 1,
  ts TEXT NOT NULL,
  mode TEXT NOT NULL CHECK (mode IN ('phrase','dialogue','exercise','vocab')),
  session_id INTEGER, phrase_id TEXT, card_id INTEGER,
  audio_path TEXT NOT NULL, duration_ms INTEGER NOT NULL,
  quality TEXT NOT NULL, target_text TEXT, asr_text TEXT,
  target_ipa TEXT, heard_ipa TEXT,
  alignment TEXT NOT NULL DEFAULT 'ok'
);
CREATE INDEX IF NOT EXISTS attempts_ts ON attempts (user_id, ts);

CREATE TABLE IF NOT EXISTS verdicts (
  attempt_id INTEGER NOT NULL REFERENCES attempts(id),
  idx INTEGER NOT NULL,
  target TEXT NOT NULL, heard TEXT,
  status TEXT NOT NULL CHECK (status IN ('correct','substituted','missing','unsure')),
  confidence REAL, t_start_ms INTEGER, t_end_ms INTEGER,
  char_start INTEGER, char_end INTEGER, word_idx INTEGER,
  contrast_id TEXT, vot_ms REAL,
  feedback TEXT CHECK (feedback IS NULL OR feedback IN ('agree','disagree')),
  PRIMARY KEY (attempt_id, idx)
);

CREATE TABLE IF NOT EXISTS abx_trials (
  id INTEGER PRIMARY KEY,
  user_id INTEGER NOT NULL DEFAULT 1,
  ts TEXT NOT NULL, contrast_id TEXT NOT NULL,
  clip_a TEXT NOT NULL, clip_b TEXT NOT NULL, correct INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS abx_contrast ON abx_trials (user_id, contrast_id, id);

-- Датасет ABX (F3.4): нарезка клипов носителей, строится scripts/build_abx.py.
-- Таблица содержимого, а не прогресса: перезаливается скриптом целиком.
CREATE TABLE IF NOT EXISTS abx_clips (
  file TEXT PRIMARY KEY,
  word TEXT NOT NULL, contrast_id TEXT NOT NULL,
  speaker TEXT, duration_ms INTEGER NOT NULL, source TEXT NOT NULL DEFAULT 'cv'
);
CREATE INDEX IF NOT EXISTS abx_clips_word ON abx_clips (word);
CREATE INDEX IF NOT EXISTS abx_clips_contrast ON abx_clips (contrast_id);

CREATE TABLE IF NOT EXISTS dialogue_sessions (
  id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL DEFAULT 1,
  topic_id TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT,
  transcript TEXT
);

-- ОПТ-9: кэш G2P. Детерминированная функция, ключ включает версию пакета.
CREATE TABLE IF NOT EXISTS g2p_cache (
  version TEXT NOT NULL,
  text TEXT NOT NULL,
  phones TEXT NOT NULL,
  PRIMARY KEY (version, text)
);

CREATE VIEW IF NOT EXISTS phoneme_progress AS
SELECT v.target AS phoneme, v.contrast_id, date(a.ts) AS day,
       COUNT(*) AS seen,
       SUM(v.status IN ('substituted','missing')) AS wrong,
       AVG(v.vot_ms) AS mean_vot
FROM verdicts v JOIN attempts a ON a.id = v.attempt_id
WHERE v.status != 'unsure'
GROUP BY v.target, v.contrast_id, date(a.ts);
"""


class Store:
    """Соединение с БД, схема и пути к файлам аудио."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.db_path = data_dir / "app.db"
        self.audio_dir = data_dir / "audio"
        self._conn: sqlite3.Connection | None = None

    # --- соединение --------------------------------------------------------

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self.audio_dir.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self.migrate()
        return self._conn

    def open(self) -> "Store":
        """Открыть соединение и довести схему до текущей версии."""
        _ = self.conn
        return self

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # --- схема -------------------------------------------------------------

    def migrate(self) -> None:
        """Создать схему и довести её до текущей версии."""
        if self._conn is None:
            raise RuntimeError("миграция вызвана без открытого соединения")
        self._conn.executescript(SCHEMA)
        self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self._conn.commit()

    # --- запросы -----------------------------------------------------------

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        return self.conn.execute(sql, params).fetchall()

    def one(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        return self.conn.execute(sql, params).fetchone()

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        cursor = self.conn.execute(sql, params)
        self.conn.commit()
        return cursor

    def executemany(self, sql: str, rows: list[tuple]) -> None:
        self.conn.executemany(sql, rows)
        self.conn.commit()

    @contextmanager
    def transaction(self):
        conn = self.conn
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    # --- кэш G2P (ОПТ-9) ---------------------------------------------------

    def g2p_cache(self) -> G2PCache:
        return G2PCache(self)

    # --- файлы аудио -------------------------------------------------------

    def attempt_audio_path(self, attempt_id: int) -> Path:
        return self.audio_dir / f"{attempt_id}.wav"

    def drop_attempt_audio(self, attempt_id: int) -> None:
        """Записи удаляются после разбора, если хранение не включено явно."""
        path = self.attempt_audio_path(attempt_id)
        path.unlink(missing_ok=True)


class G2PCache:
    """Хранилище кэша фонемизации. Ядро получает его инъекцией, а не импортом."""

    def __init__(self, store: Store) -> None:
        self._store = store

    def get(self, version: str, text: str) -> list[tuple] | None:
        row = self._store.one(
            "SELECT phones FROM g2p_cache WHERE version = ? AND text = ?", (version, text)
        )
        if row is None:
            return None
        return [tuple(item) for item in json.loads(row["phones"])]

    def put(self, version: str, text: str, phones: list[tuple]) -> None:
        self._store.execute(
            "INSERT OR REPLACE INTO g2p_cache (version, text, phones) VALUES (?,?,?)",
            (version, text, json.dumps(phones, ensure_ascii=False)),
        )
