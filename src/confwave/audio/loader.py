"""Audio file loading and metadata extraction."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from mutagen import File as MutagenFile
from mutagen.easyid3 import EasyID3
from mutagen.flac import FLAC


@dataclass
class AudioFile:
    """Represents an audio file with its metadata."""

    path: Path
    title: str
    artist: str
    duration: Optional[float] = None

    @property
    def filename(self) -> str:
        """Return the filename without the full path."""
        return self.path.name


SUPPORTED_EXTENSIONS = {".mp3", ".flac"}


def _extract_metadata(file_path: Path) -> tuple[str, str, Optional[float]]:
    """Extract title, artist and duration from an audio file.

    Args:
        file_path: Path to the audio file.

    Returns:
        Tuple of (title, artist, duration).
    """
    title = file_path.stem
    artist = "Unknown Artist"
    duration = None

    try:
        audio = MutagenFile(file_path)
        if audio is None:
            return title, artist, duration

        duration = audio.info.length if hasattr(audio.info, "length") else None

        if file_path.suffix.lower() == ".mp3":
            try:
                tags = EasyID3(file_path)
                title = tags.get("title", [title])[0]
                artist = tags.get("artist", [artist])[0]
            except Exception:
                pass
        elif file_path.suffix.lower() == ".flac":
            try:
                tags = FLAC(file_path)
                title = tags.get("title", [title])[0]
                artist = tags.get("artist", [artist])[0]
            except Exception:
                pass

    except Exception:
        pass

    return title, artist, duration


def scan_audio_files(directory: str | Path) -> Iterator[AudioFile]:
    """Scan a directory for MP3 and FLAC audio files.

    Args:
        directory: Path to the directory to scan.

    Yields:
        AudioFile objects for each found audio file.
    """
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    for root, _, files in os.walk(directory):
        for filename in files:
            file_path = Path(root) / filename
            if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                title, artist, duration = _extract_metadata(file_path)
                yield AudioFile(
                    path=file_path,
                    title=title,
                    artist=artist,
                    duration=duration,
                )
