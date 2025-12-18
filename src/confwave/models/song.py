"""Song data model."""

from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class Song:
    """Represents a song in the database."""

    id: Optional[int]
    title: str
    artist: str
    filename: str
    indexed_at: Optional[datetime] = None
    duration: Optional[float] = None  # Duration in seconds

    def __post_init__(self):
        if self.indexed_at is None:
            self.indexed_at = datetime.now()

    @property
    def duration_formatted(self) -> str:
        """Return duration as MM:SS format."""
        if self.duration is None:
            return "Unknown"
        minutes = int(self.duration // 60)
        seconds = int(self.duration % 60)
        return f"{minutes}:{seconds:02d}"
