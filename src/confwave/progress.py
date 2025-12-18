"""Progress tracking for indexing operations."""

import asyncio
import threading
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class IndexingStatus(str, Enum):
    IDLE = "idle"
    SCANNING = "scanning"
    INDEXING = "indexing"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass
class FileProgress:
    """Progress for a single file."""

    filename: str
    title: str
    artist: str
    status: str  # "pending", "processing", "completed", "error", "skipped"
    step: str = ""  # "loading", "preprocessing", "embedding", "storing"
    error: Optional[str] = None
    embeddings_count: int = 0


@dataclass
class IndexingProgress:
    """Overall indexing progress state."""

    status: IndexingStatus = IndexingStatus.IDLE
    directory: str = ""
    total_files: int = 0
    processed_files: int = 0
    current_file: Optional[str] = None
    current_file_title: Optional[str] = None
    current_file_artist: Optional[str] = None
    files: list[FileProgress] = field(default_factory=list)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None
    total_embeddings: int = 0

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "status": self.status.value,
            "directory": self.directory,
            "total_files": self.total_files,
            "processed_files": self.processed_files,
            "current_file": self.current_file,
            "current_file_title": self.current_file_title,
            "current_file_artist": self.current_file_artist,
            "files": [
                {
                    "filename": f.filename,
                    "title": f.title,
                    "artist": f.artist,
                    "status": f.status,
                    "step": f.step,
                    "error": f.error,
                    "embeddings_count": f.embeddings_count,
                }
                for f in self.files
            ],
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "error_message": self.error_message,
            "total_embeddings": self.total_embeddings,
            "percent_complete": (
                round(self.processed_files / self.total_files * 100, 1)
                if self.total_files > 0
                else 0
            ),
        }


# Global progress state
_progress = IndexingProgress()
_progress_lock = threading.Lock()
_subscribers: list[asyncio.Queue] = []


def get_progress() -> IndexingProgress:
    """Get current progress state."""
    with _progress_lock:
        return _progress


def reset_progress() -> None:
    """Reset progress state."""
    global _progress
    with _progress_lock:
        _progress = IndexingProgress()


def update_progress(**kwargs) -> None:
    """Update progress state and notify subscribers."""
    global _progress
    with _progress_lock:
        for key, value in kwargs.items():
            if hasattr(_progress, key):
                setattr(_progress, key, value)

    # Notify async subscribers
    _notify_subscribers()


def add_file_progress(file_progress: FileProgress) -> None:
    """Add a file to the progress list."""
    with _progress_lock:
        _progress.files.append(file_progress)
    _notify_subscribers()


def update_file_progress(filename: str, **kwargs) -> None:
    """Update progress for a specific file."""
    with _progress_lock:
        for f in _progress.files:
            if f.filename == filename:
                for key, value in kwargs.items():
                    if hasattr(f, key):
                        setattr(f, key, value)
                break
    _notify_subscribers()


def _notify_subscribers() -> None:
    """Notify all async subscribers of progress update."""
    progress_dict = _progress.to_dict()
    for queue in _subscribers[:]:
        try:
            queue.put_nowait(progress_dict)
        except asyncio.QueueFull:
            pass
        except Exception:
            pass


def subscribe() -> asyncio.Queue:
    """Subscribe to progress updates."""
    queue = asyncio.Queue(maxsize=10)
    _subscribers.append(queue)
    return queue


def unsubscribe(queue: asyncio.Queue) -> None:
    """Unsubscribe from progress updates."""
    if queue in _subscribers:
        _subscribers.remove(queue)
