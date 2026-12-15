from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType

from war3_solo_coach.state.models import CampStatus, CreepCampState, VoiceAlert

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT,
    ended_at TEXT,
    player_race TEXT,
    enemy_race TEXT,
    map_name TEXT,
    result TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS match_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    elapsed_s REAL,
    event_type TEXT,
    payload_json TEXT
);

CREATE TABLE IF NOT EXISTS camp_states (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    camp_id TEXT,
    tier TEXT,
    quadrant TEXT,
    status TEXT,
    updated_at_s REAL,
    PRIMARY KEY(session_id, camp_id)
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    elapsed_s REAL,
    rule_id TEXT,
    priority INTEGER,
    text TEXT,
    dismissed INTEGER DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_alerts_session_rule ON alerts(session_id, rule_id);
CREATE INDEX IF NOT EXISTS idx_match_events_session ON match_events(session_id);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._closed = False
        try:
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()
        except Exception:
            self._conn.close()
            self._closed = True
            raise

    def __enter__(self) -> SessionStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._conn.close()
            self._closed = True

    def start_session(
        self,
        player_race: str,
        map_name: str = "",
        enemy_race: str | None = None,
    ) -> int:
        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO sessions (started_at, player_race, enemy_race, map_name)
                VALUES (?, ?, ?, ?)
                """,
                (_utc_now_iso(), player_race, enemy_race, map_name),
            )
        if cursor.lastrowid is None:
            raise RuntimeError("Failed to create session row")
        return int(cursor.lastrowid)

    def update_session_map(self, session_id: int, map_name: str) -> None:
        with self._conn:
            self._conn.execute(
                """
                UPDATE sessions
                SET map_name = ?
                WHERE id = ?
                """,
                (map_name, session_id),
            )

    def finish_session(
        self,
        session_id: int,
        result: str = "unknown",
        enemy_race: str | None = None,
        notes: str = "",
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                UPDATE sessions
                SET ended_at = ?,
                    result = ?,
                    enemy_race = COALESCE(?, enemy_race),
                    notes = ?
                WHERE id = ?
                """,
                (_utc_now_iso(), result, enemy_race, notes, session_id),
            )

    def log_event(
        self,
        session_id: int,
        elapsed_s: float,
        event_type: str,
        payload: dict[str, object],
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO match_events (session_id, elapsed_s, event_type, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    session_id,
                    elapsed_s,
                    event_type,
                    json.dumps(payload, ensure_ascii=False, default=str),
                ),
            )

    def upsert_camp(self, session_id: int, camp: CreepCampState) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO camp_states (session_id, camp_id, tier, quadrant, status, updated_at_s)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, camp_id) DO UPDATE SET
                    tier = excluded.tier,
                    quadrant = excluded.quadrant,
                    status = excluded.status,
                    updated_at_s = excluded.updated_at_s
                """,
                (
                    session_id,
                    camp.camp_id,
                    camp.tier,
                    camp.quadrant,
                    camp.status.value,
                    camp.last_seen_s,
                ),
            )

    def get_camps(self, session_id: int) -> dict[str, CreepCampState]:
        rows = self._conn.execute(
            """
            SELECT camp_id, tier, quadrant, status, updated_at_s
            FROM camp_states
            WHERE session_id = ?
            ORDER BY camp_id ASC
            """,
            (session_id,),
        ).fetchall()
        return {
            str(row["camp_id"]): CreepCampState(
                camp_id=str(row["camp_id"]),
                tier=row["tier"],
                quadrant=str(row["quadrant"]),
                status=CampStatus(row["status"]),
                last_seen_s=float(row["updated_at_s"]),
            )
            for row in rows
        }

    def log_alert(
        self,
        session_id: int,
        alert: VoiceAlert,
        lang: str = "zh",
        dismissed: bool = False,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO alerts (session_id, elapsed_s, rule_id, priority, text, dismissed)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    alert.created_at,
                    alert.rule_id,
                    int(alert.priority),
                    alert.text_for(lang),
                    1 if dismissed else 0,
                ),
            )

    def mark_alert_dismissed(self, session_id: int, rule_id: str) -> None:
        with self._conn:
            self._conn.execute(
                """
                UPDATE alerts
                SET dismissed = 1
                WHERE id = (
                    SELECT id
                    FROM alerts
                    WHERE session_id = ? AND rule_id = ?
                    ORDER BY id DESC
                    LIMIT 1
                )
                """,
                (session_id, rule_id),
            )

    def recent_weakness_summary(
        self,
        player_race: str,
        enemy_race: str | None = None,
        limit_sessions: int = 10,
    ) -> dict[str, int]:
        if limit_sessions <= 0:
            return {}
        rows = self._conn.execute(
            """
            WITH recent_sessions AS (
                SELECT id
                FROM sessions
                WHERE player_race = ?
                  AND (? IS NULL OR enemy_race = ?)
                ORDER BY id DESC
                LIMIT ?
            )
            SELECT a.rule_id, COUNT(*) AS cnt
            FROM alerts a
            INNER JOIN recent_sessions rs ON rs.id = a.session_id
            GROUP BY a.rule_id
            ORDER BY cnt DESC, a.rule_id ASC
            """,
            (player_race, enemy_race, enemy_race, limit_sessions),
        ).fetchall()
        return {str(row["rule_id"]): int(row["cnt"]) for row in rows}
