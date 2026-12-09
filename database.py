
import sqlite3
from pathlib import Path


# -----------------------------------
# Database Configuration
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "telecom_feedback.db"


# -----------------------------------
# Database Initialization
# -----------------------------------

def init_db():

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                complaint TEXT NOT NULL,

                sentiment TEXT,

                category TEXT,

                ai_response TEXT,

                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


# Initialize database
init_db()


# -----------------------------------
# Save Customer Feedback
# -----------------------------------

def save_feedback(
    complaint,
    sentiment,
    category,
    ai_response
):

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute(
            """
            INSERT INTO feedback
            (
                complaint,
                sentiment,
                category,
                ai_response
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                complaint,
                sentiment,
                category,
                ai_response
            )
        )

        conn.commit()


# -----------------------------------
# Fetch All Customer Feedback
# -----------------------------------

def fetch_feedback():

    with sqlite3.connect(DB_PATH) as conn:

        cursor = conn.execute(
            """
            SELECT
                id,
                complaint,
                sentiment,
                category,
                ai_response,
                timestamp
            FROM feedback
            ORDER BY timestamp DESC
            """
        )

        return cursor.fetchall()
