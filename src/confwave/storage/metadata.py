"""SQLite metadata storage for songs."""

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

from confwave.models.song import Song

DEFAULT_DB_PATH = "metadata.db"


class MetadataStore:
    """Store song metadata in SQLite database."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        """Initialize metadata store.

        Args:
            db_path: Path to the SQLite database file.
        """
        self._db_path = Path(db_path)
        self._conn: Optional[sqlite3.Connection] = None

    def connect(self) -> None:
        """Connect to the database and create tables if needed."""
        # check_same_thread=False allows connection to be used from any thread
        # This is safe as long as we don't use the connection concurrently
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def disconnect(self) -> None:
        """Close the database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None

    @property
    def connection(self) -> sqlite3.Connection:
        """Get the database connection."""
        if self._conn is None:
            raise RuntimeError("Database not connected. Call connect() first.")
        return self._conn

    def _create_tables(self) -> None:
        """Create database tables if they don't exist."""
        cursor = self.connection.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS songs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                artist TEXT NOT NULL,
                filename TEXT NOT NULL UNIQUE,
                indexed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                duration REAL
            )
        """)
        self.connection.commit()
        # Run migrations for existing databases
        self._migrate()

    def _migrate(self) -> None:
        """Run database migrations for schema changes."""
        cursor = self.connection.cursor()
        # Check if duration column exists
        cursor.execute("PRAGMA table_info(songs)")
        columns = [row[1] for row in cursor.fetchall()]
        if "duration" not in columns:
            cursor.execute("ALTER TABLE songs ADD COLUMN duration REAL")
            self.connection.commit()

    def add_song(self, song: Song) -> int:
        """Add a song to the database.

        Args:
            song: Song object to add.

        Returns:
            ID of the inserted song.
        """
        cursor = self.connection.cursor()
        cursor.execute(
            """
            INSERT INTO songs (title, artist, filename, indexed_at, duration)
            VALUES (?, ?, ?, ?, ?)
            """,
            (song.title, song.artist, song.filename, song.indexed_at, song.duration),
        )
        self.connection.commit()
        return cursor.lastrowid

    def get_song_by_id(self, song_id: int) -> Optional[Song]:
        """Get a song by its ID.

        Args:
            song_id: ID of the song to retrieve.

        Returns:
            Song object or None if not found.
        """
        cursor = self.connection.cursor()
        cursor.execute("SELECT * FROM songs WHERE id = ?", (song_id,))
        row = cursor.fetchone()

        if row is None:
            return None

        return Song(
            id=row["id"],
            title=row["title"],
            artist=row["artist"],
            filename=row["filename"],
            indexed_at=datetime.fromisoformat(row["indexed_at"]),
            duration=row["duration"],
        )

    def get_song_by_filename(self, filename: str) -> Optional[Song]:
        """Get a song by its filename.

        Args:
            filename: Filename of the song.

        Returns:
            Song object or None if not found.
        """
        cursor = self.connection.cursor()
        cursor.execute("SELECT * FROM songs WHERE filename = ?", (filename,))
        row = cursor.fetchone()

        if row is None:
            return None

        return Song(
            id=row["id"],
            title=row["title"],
            artist=row["artist"],
            filename=row["filename"],
            indexed_at=datetime.fromisoformat(row["indexed_at"]),
            duration=row["duration"],
        )

    def song_exists(self, filename: str) -> bool:
        """Check if a song with the given filename exists.

        Args:
            filename: Filename to check.

        Returns:
            True if song exists, False otherwise.
        """
        cursor = self.connection.cursor()
        cursor.execute("SELECT 1 FROM songs WHERE filename = ?", (filename,))
        return cursor.fetchone() is not None

    def delete_song(self, song_id: int) -> None:
        """Delete a song from the database.

        Args:
            song_id: ID of the song to delete.
        """
        cursor = self.connection.cursor()
        cursor.execute("DELETE FROM songs WHERE id = ?", (song_id,))
        self.connection.commit()

    def get_all_songs(self) -> list[Song]:
        """Get all songs in the database.

        Returns:
            List of all Song objects.
        """
        cursor = self.connection.cursor()
        cursor.execute("SELECT * FROM songs ORDER BY indexed_at DESC")
        rows = cursor.fetchall()

        return [
            Song(
                id=row["id"],
                title=row["title"],
                artist=row["artist"],
                filename=row["filename"],
                indexed_at=datetime.fromisoformat(row["indexed_at"]),
                duration=row["duration"],
            )
            for row in rows
        ]

    def update_song_duration(self, song_id: int, duration: float) -> None:
        """Update the duration of an existing song.

        Args:
            song_id: ID of the song to update.
            duration: Duration in seconds.
        """
        cursor = self.connection.cursor()
        cursor.execute(
            "UPDATE songs SET duration = ? WHERE id = ?",
            (duration, song_id),
        )
        self.connection.commit()

    def get_song_count(self) -> int:
        """Get total number of songs in the database."""
        cursor = self.connection.cursor()
        cursor.execute("SELECT COUNT(*) FROM songs")
        return cursor.fetchone()[0]

    def clear_all(self) -> int:
        """Delete all songs from the database.

        Returns:
            Number of songs deleted.
        """
        cursor = self.connection.cursor()
        cursor.execute("SELECT COUNT(*) FROM songs")
        count = cursor.fetchone()[0]
        cursor.execute("DELETE FROM songs")
        # Reset autoincrement counter
        cursor.execute("DELETE FROM sqlite_sequence WHERE name='songs'")
        self.connection.commit()
        return count

    def delete_database_file(self) -> bool:
        """Delete the database file entirely.

        Must disconnect first. Useful for complete reset.

        Returns:
            True if file was deleted, False if it didn't exist.
        """
        self.disconnect()
        if self._db_path.exists():
            self._db_path.unlink()
            return True
        return False
