
from pathlib import Path
from datetime import datetime
import json
import sqlite3


# Project root: Campus-Sentinel-AI
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DB_PATH = PROJECT_ROOT / "data" / "campus_sentinel.db"

VALID_STATUSES = {
    "Pending Review",
    "Follow-up Requested",
    "Dismissed",
}


def get_connection():
    """Open a connection to the local alert database."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    """Create the alerts table if it does not exist."""
    connection = get_connection()

    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source_name TEXT NOT NULL,
                detections_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Pending Review',
                reviewer_note TEXT NOT NULL DEFAULT ''
            )
            """
        )
        connection.commit()
    finally:
        connection.close()


def create_alert(source_name, detections):
    """Save a detection result as a pending human-review alert."""
    if not detections:
        raise ValueError("Cannot submit an empty detection result.")

    init_db()

    created_at = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    detections_json = json.dumps(detections)

    connection = get_connection()

    try:
        cursor = connection.execute(
            """
            INSERT INTO alerts (
                created_at,
                source_name,
                detections_json,
                status,
                reviewer_note
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                created_at,
                source_name,
                detections_json,
                "Pending Review",
                "",
            ),
        )

        connection.commit()
        return cursor.lastrowid

    finally:
        connection.close()


def get_alerts():
    """Return recent alerts, newest first."""
    init_db()
    connection = get_connection()

    try:
        rows = connection.execute(
            """
            SELECT *
            FROM alerts
            ORDER BY id DESC
            LIMIT 100
            """
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        connection.close()


def update_alert(alert_id, status, reviewer_note=""):
    """Save a human review decision and its optional notes."""
    if status not in VALID_STATUSES:
        raise ValueError("Invalid review status.")

    init_db()
    connection = get_connection()

    try:
        cursor = connection.execute(
            """
            UPDATE alerts
            SET status = ?, reviewer_note = ?
            WHERE id = ?
            """,
            (status, reviewer_note.strip(), alert_id),
        )

        connection.commit()

        if cursor.rowcount == 0:
            raise ValueError(f"Alert #{alert_id} was not found.")

    finally:
        connection.close()
