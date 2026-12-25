"""Local, account-scoped RallyIQ match and feedback storage.

Passwords are stored only as scrypt hashes. Videos are never written to this
database; only structured analysis summaries, event rows, and human labels are
persisted. Configure RALLYIQ_DB_PATH to use a persistent mounted volume.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


DEFAULT_DB_PATH = Path(
    os.environ.get(
        "RALLYIQ_DB_PATH",
        str(Path(__file__).resolve().parent.parent / "data" / "rallyiq_accounts.sqlite3"),
    )
)
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


def _connect(db_path: str | Path | None = None):
    path = Path(db_path or DEFAULT_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    return connection


@contextmanager
def _connection(db_path: str | Path | None = None):
    connection = _connect(db_path)
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database(db_path: str | Path | None = None):
    with _connection(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS matches (
                match_pk INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                match_key TEXT NOT NULL,
                video_name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                summary_json TEXT NOT NULL,
                events_json TEXT NOT NULL,
                movement_json TEXT NOT NULL,
                trajectory_events_json TEXT NOT NULL DEFAULT '[]',
                UNIQUE(user_id, match_key)
            );

            CREATE TABLE IF NOT EXISTS event_reviews (
                review_pk INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                match_key TEXT NOT NULL,
                event_id TEXT NOT NULL,
                reviewed INTEGER NOT NULL DEFAULT 0,
                contact_confirmed INTEGER NOT NULL DEFAULT 0,
                corrected_shot_type TEXT,
                coach_rating REAL,
                point_winner_id INTEGER,
                coach_note TEXT,
                updated_at TEXT NOT NULL,
                UNIQUE(user_id, match_key, event_id)
            );

            CREATE TABLE IF NOT EXISTS coach_plans (
                plan_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                match_key TEXT,
                focus TEXT NOT NULL,
                created_at TEXT NOT NULL,
                plan_json TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_coach_plans_user_date
                ON coach_plans(user_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_matches_user_date
                ON matches(user_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_reviews_user_match
                ON event_reviews(user_id, match_key);
            """
        )
        match_columns = {row["name"] for row in connection.execute("PRAGMA table_info(matches)").fetchall()}
        if "self_track_id" not in match_columns:
            connection.execute("ALTER TABLE matches ADD COLUMN self_track_id TEXT")
        if "trajectory_events_json" not in match_columns:
            connection.execute("ALTER TABLE matches ADD COLUMN trajectory_events_json TEXT NOT NULL DEFAULT '[]'")


def _hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=2**14,
        r=8,
        p=1,
        dklen=64,
    )


def create_user(username: str, password: str, db_path: str | Path | None = None):
    username = (username or "").strip()
    if not USERNAME_PATTERN.fullmatch(username):
        raise ValueError("Username must be 3–32 characters: letters, numbers, period, dash, or underscore.")
    if not password or len(password) < 10:
        raise ValueError("Password must be at least 10 characters.")
    salt = secrets.token_bytes(16)
    password_hash = _hash_password(password, salt)
    user_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat()
    initialize_database(db_path)
    try:
        with _connection(db_path) as connection:
            connection.execute(
                "INSERT INTO users(user_id, username, salt, password_hash, created_at) VALUES(?,?,?,?,?)",
                (user_id, username, salt, password_hash, created_at),
            )
    except sqlite3.IntegrityError as exc:
        raise ValueError("That username is already registered.") from exc
    return {"user_id": user_id, "username": username}


def authenticate_user(username: str, password: str, db_path: str | Path | None = None):
    initialize_database(db_path)
    with _connection(db_path) as connection:
        row = connection.execute(
            "SELECT user_id, username, salt, password_hash FROM users WHERE username = ? COLLATE NOCASE",
            ((username or "").strip(),),
        ).fetchone()
    if row is None:
        return None
    candidate = _hash_password(password or "", row["salt"])
    if not secrets.compare_digest(candidate, row["password_hash"]):
        return None
    return {"user_id": row["user_id"], "username": row["username"]}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, float):
        import math
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool, float)):
        return value
    return str(value)


def save_match(
    user_id: str,
    match_key: str,
    video_name: str,
    summary: dict,
    events: Iterable[dict],
    movement: Iterable[dict],
    db_path: str | Path | None = None,
    trajectory_events: Iterable[dict] = (),
):
    initialize_database(db_path)
    timestamp = datetime.now(timezone.utc).isoformat()
    summary_json = json.dumps(_json_safe(summary), separators=(",", ":"))
    events_json = json.dumps(_json_safe(list(events)), separators=(",", ":"))
    movement_json = json.dumps(_json_safe(list(movement)), separators=(",", ":"))
    trajectory_events_json = json.dumps(_json_safe(list(trajectory_events)), separators=(",", ":"))
    with _connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO matches(user_id, match_key, video_name, created_at, summary_json, events_json, movement_json, trajectory_events_json)
            VALUES(?,?,?,?,?,?,?,?)
            ON CONFLICT(user_id, match_key) DO UPDATE SET
                video_name=excluded.video_name,
                summary_json=excluded.summary_json,
                events_json=excluded.events_json,
                movement_json=excluded.movement_json,
                trajectory_events_json=excluded.trajectory_events_json
            """,
            (user_id, match_key, Path(video_name).name, timestamp, summary_json, events_json, movement_json, trajectory_events_json),
        )


def list_matches(user_id: str, limit: int | None = 20, db_path: str | Path | None = None):
    initialize_database(db_path)
    with _connection(db_path) as connection:
        if limit is None:
            rows = connection.execute(
                """
                SELECT match_key, video_name, created_at, summary_json, trajectory_events_json
                FROM matches
                WHERE user_id = ?
                ORDER BY created_at DESC
                """,
                (user_id,),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT match_key, video_name, created_at, summary_json, trajectory_events_json
                FROM matches
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (user_id, max(1, min(int(limit), 100))),
            ).fetchall()
    output = []
    for row in rows:
        output.append(
            {
                "match_key": row["match_key"],
                "video_name": row["video_name"],
                "created_at": row["created_at"],
                "summary": json.loads(row["summary_json"]),
                "trajectory_events": json.loads(row["trajectory_events_json"] or "[]"),
            }
        )
    return output


def save_event_reviews(
    user_id: str,
    match_key: str,
    reviews: Iterable[dict],
    db_path: str | Path | None = None,
):
    initialize_database(db_path)
    timestamp = datetime.now(timezone.utc).isoformat()
    records = []
    for row in reviews:
        event_id = str(row.get("event_id", "")).strip()
        if not event_id:
            continue
        coach_rating = row.get("coach_rating")
        if coach_rating is not None:
            try:
                coach_rating = float(coach_rating)
            except (TypeError, ValueError) as exc:
                raise ValueError("Coach rating must be a number from 1 to 5.") from exc
            if not 1.0 <= coach_rating <= 5.0:
                raise ValueError("Coach rating must be between 1 and 5.")
        point_winner_id = row.get("point_winner_id")
        if point_winner_id is not None:
            try:
                point_winner_id = int(point_winner_id)
            except (TypeError, ValueError) as exc:
                raise ValueError("Point winner ID must be a positive integer.") from exc
            if point_winner_id <= 0:
                raise ValueError("Point winner ID must be a positive integer.")
        records.append(
            (
                user_id,
                match_key,
                event_id,
                int(bool(row.get("reviewed", False))),
                int(bool(row.get("contact_confirmed", False))),
                row.get("corrected_shot_type"),
                coach_rating,
                point_winner_id,
                str(row.get("coach_note", ""))[:240],
                timestamp,
            )
        )
    with _connection(db_path) as connection:
        match_row = connection.execute(
            "SELECT events_json, trajectory_events_json FROM matches WHERE user_id=? AND match_key=?",
            (user_id, match_key),
        ).fetchone()
        if match_row is None:
            raise ValueError("Review labels can only be saved to a match in this account.")
        valid_event_ids = {
            str(item.get("event_id", "")).strip()
            for item in json.loads(match_row["events_json"] or "[]")
        }
        valid_event_ids.update(
            str(item.get("trajectory_event_id", "")).strip()
            for item in json.loads(match_row["trajectory_events_json"] or "[]")
        )
        invalid_event_ids = {record[2] for record in records} - valid_event_ids
        if invalid_event_ids:
            raise ValueError(
                "Review labels contain event IDs that were not detected in this match: "
                + ", ".join(sorted(invalid_event_ids))
            )
        connection.executemany(
            """
            INSERT INTO event_reviews(
                user_id, match_key, event_id, reviewed, contact_confirmed,
                corrected_shot_type, coach_rating, point_winner_id, coach_note, updated_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(user_id, match_key, event_id) DO UPDATE SET
                reviewed=excluded.reviewed,
                contact_confirmed=excluded.contact_confirmed,
                corrected_shot_type=excluded.corrected_shot_type,
                coach_rating=excluded.coach_rating,
                point_winner_id=excluded.point_winner_id,
                coach_note=excluded.coach_note,
                updated_at=excluded.updated_at
            """,
            records,
        )


def list_event_reviews(user_id: str, match_key: str, db_path: str | Path | None = None):
    initialize_database(db_path)
    with _connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT event_id, reviewed, contact_confirmed, corrected_shot_type,
                   coach_rating, point_winner_id, coach_note, updated_at
            FROM event_reviews
            WHERE user_id = ? AND match_key = ?
            ORDER BY event_id
            """,
            (user_id, match_key),
        ).fetchall()
    return [dict(row) for row in rows]


def get_player_track_choice(user_id: str, match_key: str, db_path: str | Path | None = None):
    initialize_database(db_path)
    with _connection(db_path) as connection:
        row = connection.execute(
            "SELECT self_track_id FROM matches WHERE user_id=? AND match_key=?",
            (user_id, match_key),
        ).fetchone()
    return row["self_track_id"] if row else None


def save_player_track(user_id: str, match_key: str, track_id: str, db_path: str | Path | None = None):
    """Persist the account holder's own tracked player identity for a match."""
    if not track_id or not str(track_id).startswith("player_"):
        raise ValueError("Choose one of RallyIQ's detected player tracks.")
    initialize_database(db_path)
    with _connection(db_path) as connection:
        row = connection.execute(
            "SELECT summary_json FROM matches WHERE user_id=? AND match_key=?",
            (user_id, match_key),
        ).fetchone()
        if row is None:
            raise ValueError("This match is not saved in your account.")
        movement = json.loads(row["summary_json"]).get("player_movement", [])
        available_tracks = {str(item.get("track_id")) for item in movement}
        if str(track_id) not in available_tracks:
            raise ValueError("That player track was not detected in this match.")
        connection.execute(
            "UPDATE matches SET self_track_id=? WHERE user_id=? AND match_key=?",
            (str(track_id), user_id, match_key),
        )


def player_history(user_id: str, db_path: str | Path | None = None):
    """Return movement rows only for tracks explicitly assigned as self."""
    initialize_database(db_path)
    with _connection(db_path) as connection:
        rows = connection.execute(
            "SELECT match_key, video_name, created_at, self_track_id, summary_json FROM matches WHERE user_id=? AND self_track_id IS NOT NULL ORDER BY created_at ASC",
            (user_id,),
        ).fetchall()
    history = []
    for row in rows:
        summary = json.loads(row["summary_json"])
        selected = next((item for item in summary.get("player_movement", []) if item.get("track_id") == row["self_track_id"]), None)
        if selected is None:
            continue
        history.append({
            "match_key": row["match_key"],
            "video_name": row["video_name"],
            "created_at": row["created_at"],
            "track_id": row["self_track_id"],
            **selected,
        })
    return history


def profile_summary(user_id: str, db_path: str | Path | None = None):
    """Return private account totals and movement baselines for self-assigned tracks."""
    matches = list_matches(user_id, limit=None, db_path=db_path)
    total_events = sum(int(match["summary"].get("candidate_shot_events", 0)) for match in matches)
    total_reviews = sum(len(list_event_reviews(user_id, match["match_key"], db_path)) for match in matches)
    history = player_history(user_id, db_path)
    import statistics
    distances = [float(item["distance_m"]) for item in history if item.get("distance_m") is not None]
    per_minute = [float(item["distance_m_per_min"]) for item in history if item.get("distance_m_per_min") is not None]
    coverages = [float(item["coverage_area_m2"]) for item in history if item.get("coverage_area_m2") is not None]
    return {
        "matches_saved": len(matches),
        "candidate_events": total_events,
        "review_labels": total_reviews,
        "matches_with_self_track": len(history),
        "median_self_distance_m": statistics.median(distances) if distances else None,
        "median_self_distance_per_min": statistics.median(per_minute) if per_minute else None,
        "median_self_coverage_area_m2": statistics.median(coverages) if coverages else None,
        "history_is_private_to_user_id": user_id,
    }


def get_player_training_rows(user_id: str, db_path: str | Path | None = None):
    """Build training rows only from this account's own confirmed, rated contacts.

    The hitter must match the explicitly selected self-track for that match.
    Opponent events, unconfirmed detections, unreviewed rows, and missing coach
    ratings are excluded before the data leaves the storage layer.
    """
    initialize_database(db_path)
    with _connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT m.match_key, m.self_track_id, m.events_json,
                   r.event_id, r.reviewed, r.contact_confirmed,
                   r.corrected_shot_type, r.coach_rating
            FROM matches AS m
            JOIN event_reviews AS r
              ON r.user_id = m.user_id AND r.match_key = m.match_key
            WHERE m.user_id = ?
              AND m.self_track_id IS NOT NULL
              AND r.reviewed = 1
              AND r.contact_confirmed = 1
              AND r.coach_rating IS NOT NULL
            """,
            (user_id,),
        ).fetchall()

    output = []
    invalid_types = {"", "unclassified", "not a contact", "unclear"}
    for row in rows:
        track_text = str(row["self_track_id"] or "")
        if not track_text.startswith("player_"):
            continue
        try:
            self_track_id = int(track_text.split("_", 1)[1])
        except (ValueError, IndexError):
            continue
        event = next(
            (
                item for item in json.loads(row["events_json"] or "[]")
                if str(item.get("event_id", "")) == str(row["event_id"])
            ),
            None,
        )
        if event is None or int(event.get("hitter_id", -1)) != self_track_id:
            continue
        corrected = str(row["corrected_shot_type"] or "").strip().lower()
        if corrected in invalid_types:
            continue
        output.append(
            {
                "user_match_key": row["match_key"],
                "event_id": row["event_id"],
                "candidate_shot_type": str(event.get("shot_type") or "unknown"),
                "corrected_shot_type": corrected,
                "candidate_confidence": event.get("candidate_confidence"),
                "contact_distance_ratio": event.get("contact_distance_ratio"),
                "hitter_x": event.get("hitter_x"),
                "hitter_y": event.get("hitter_y"),
                "opponent_x": event.get("opponent_x"),
                "opponent_y": event.get("opponent_y"),
                "coach_rating": float(row["coach_rating"]),
            }
        )
    return output


def player_feedback_summary(user_id: str, db_path: str | Path | None = None):
    """Summarize coach-reviewed events only when the hitter matches self-track assignment."""
    initialize_database(db_path)
    with _connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT m.match_key, m.self_track_id, m.events_json,
                   r.event_id, r.reviewed, r.contact_confirmed,
                   r.corrected_shot_type, r.coach_rating, r.point_winner_id
            FROM matches AS m
            JOIN event_reviews AS r
              ON r.user_id = m.user_id AND r.match_key = m.match_key
            WHERE m.user_id = ? AND m.self_track_id IS NOT NULL AND r.reviewed = 1
            """,
            (user_id,),
        ).fetchall()
    import statistics
    by_type = {}
    candidates_reviewed = 0
    contact_confirmed_count = 0
    classified_confirmed_count = 0
    point_results = {}
    for row in rows:
        track_text = str(row["self_track_id"] or "")
        if not track_text.startswith("player_"):
            continue
        try:
            self_track_id = int(track_text.split("_", 1)[1])
        except (ValueError, IndexError):
            continue
        events = json.loads(row["events_json"])
        event = next((item for item in events if item.get("event_id") == row["event_id"]), None)
        if event is None or int(event.get("hitter_id", -1)) != self_track_id:
            continue
        candidates_reviewed += 1
        if not row["contact_confirmed"]:
            continue
        contact_confirmed_count += 1
        corrected = str(row["corrected_shot_type"] or "unclassified").strip().lower()
        if corrected in {"", "unclassified", "not a contact", "unclear"}:
            continue
        classified_confirmed_count += 1
        entry = by_type.setdefault(corrected, {"shot_type": corrected, "count": 0, "ratings": []})
        entry["count"] += 1
        if row["coach_rating"] is not None:
            entry["ratings"].append(float(row["coach_rating"]))
        winner = row["point_winner_id"]
        point_id = event.get("point_id")
        if winner is not None and point_id:
            key = (row["match_key"], str(point_id))
            point_results[key] = int(winner) == self_track_id
    shot_summary = []
    for entry in by_type.values():
        ratings = entry.pop("ratings")
        shot_summary.append({
            **entry,
            "coach_rating_count": len(ratings),
            "mean_coach_rating": round(statistics.mean(ratings), 2) if ratings else None,
        })
    shot_summary.sort(key=lambda item: (-item["count"], item["shot_type"]))
    known_points = list(point_results.values())
    return {
        "reviewed_candidate_events": candidates_reviewed,
        "contact_confirmed_events": contact_confirmed_count,
        "confirmed_and_classified_events": classified_confirmed_count,
        "contact_confirmation_rate": round(contact_confirmed_count / candidates_reviewed, 3) if candidates_reviewed else None,
        "shot_type_summary": shot_summary,
        "known_points": len(known_points),
        "point_win_rate": round(sum(known_points) / len(known_points), 3) if known_points else None,
        "scope": "only account-owned matches and explicitly selected self-player tracks",
    }

def export_user_data(user_id: str, db_path: str | Path | None = None):
    """Export account-owned structured data without password hashes or videos."""
    initialize_database(db_path)
    with _connection(db_path) as connection:
        user = connection.execute(
            "SELECT user_id, username, created_at FROM users WHERE user_id=?",
            (user_id,),
        ).fetchone()
    if user is None:
        raise ValueError("Account does not exist.")
    matches = list_matches(user_id, limit=None, db_path=db_path)
    output_matches = []
    for match in matches:
        with _connection(db_path) as connection:
            row = connection.execute(
                "SELECT events_json, movement_json, trajectory_events_json, self_track_id FROM matches WHERE user_id=? AND match_key=?",
                (user_id, match["match_key"]),
            ).fetchone()
        output_matches.append({
            **match,
            "events": json.loads(row["events_json"]),
            "movement": json.loads(row["movement_json"]),
            "trajectory_events": json.loads(row["trajectory_events_json"] or "[]"),
            "self_track_id": row["self_track_id"],
            "event_reviews": list_event_reviews(user_id, match["match_key"], db_path),
        })
    private_model_export = None
    try:
        from .player_feedback_model import load_private_feedback_model
        private_bundle = load_private_feedback_model(user_id)
        if private_bundle is not None:
            metadata = private_bundle.get("metadata", {})
            private_model_export = {
                "purpose": metadata.get("purpose"),
                "metrics": metadata.get("metrics"),
                "trained_examples": metadata.get("trained_examples"),
                "trained_matches": metadata.get("trained_matches"),
                "scope": metadata.get("scope"),
                "binary_artifact_included": False,
            }
    except Exception as exc:
        private_model_export = {
            "status": "unavailable",
            "reason": type(exc).__name__,
            "binary_artifact_included": False,
        }
    return {
        "account": dict(user),
        "matches": output_matches,
        "coach_training_plans": list_coach_plans(user_id, limit=None, db_path=db_path),
        "player_history": player_history(user_id, db_path),
        "coach_feedback_summary": player_feedback_summary(user_id, db_path),
        "private_coach_rating_model": private_model_export,
        "uploaded_videos_included": False,
    }


def delete_user(user_id: str, db_path: str | Path | None = None):
    """Delete account records and its separate private model artifact directory."""
    initialize_database(db_path)
    with _connection(db_path) as connection:
        cursor = connection.execute("DELETE FROM users WHERE user_id=?", (user_id,))
        deleted = cursor.rowcount > 0
    if deleted:
        try:
            import shutil
            from .player_feedback_model import personal_model_directory
            shutil.rmtree(personal_model_directory(user_id), ignore_errors=True)
        except Exception:
            # Database deletion remains authoritative even if an optional
            # personal-model artifact is already absent or cannot be removed.
            pass
    return deleted

def save_coach_plan(
    user_id: str,
    plan: dict,
    match_key: str | None = None,
    db_path: str | Path | None = None,
):
    """Persist a player's generated coaching plan to their private account."""
    if not isinstance(plan, dict) or not isinstance(plan.get("sessions"), list) or not plan["sessions"]:
        raise ValueError("A valid coaching plan with at least one session is required.")
    focus = str(plan.get("focus") or "").strip()
    if not focus or len(focus) > 120:
        raise ValueError("A valid coaching focus is required.")
    plan_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat()
    plan_json = json.dumps(_json_safe(plan), separators=(",", ":"), allow_nan=False)
    initialize_database(db_path)
    with _connection(db_path) as connection:
        exists = connection.execute("SELECT 1 FROM users WHERE user_id=?", (user_id,)).fetchone()
        if exists is None:
            raise ValueError("Account does not exist.")
        connection.execute(
            "INSERT INTO coach_plans(plan_id, user_id, match_key, focus, created_at, plan_json) VALUES(?,?,?,?,?,?)",
            (plan_id, user_id, str(match_key) if match_key else None, focus, created_at, plan_json),
        )
    return plan_id


def list_coach_plans(
    user_id: str,
    limit: int | None = 20,
    db_path: str | Path | None = None,
):
    """List only the authenticated player's saved training plans."""
    initialize_database(db_path)
    sql = (
        "SELECT plan_id, match_key, focus, created_at, plan_json "
        "FROM coach_plans WHERE user_id=? ORDER BY created_at DESC, rowid DESC"
    )
    params: tuple = (user_id,)
    if limit is not None:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("Plan limit must be a positive integer or None.")
        sql += " LIMIT ?"
        params = (user_id, limit)
    with _connection(db_path) as connection:
        rows = connection.execute(sql, params).fetchall()
    return [
        {
            "plan_id": row["plan_id"],
            "match_key": row["match_key"],
            "focus": row["focus"],
            "created_at": row["created_at"],
            "plan": json.loads(row["plan_json"]),
        }
        for row in rows
    ]

