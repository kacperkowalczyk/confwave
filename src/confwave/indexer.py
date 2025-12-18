"""Main indexer orchestration module."""

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from tqdm import tqdm

from confwave.audio.loader import AudioFile, scan_audio_files
from confwave.audio.preprocess import preprocess_audio
from confwave.embedding import BaseEmbedder, YAMNetEmbedder, get_embedder
from confwave.embedding.base import EmbeddingSegment
from confwave.models.song import Song
from confwave.progress import (
    FileProgress,
    IndexingStatus,
    add_file_progress,
    reset_progress,
    update_file_progress,
    update_progress,
)
from confwave.storage.metadata import MetadataStore
from confwave.storage.milvus import MilvusStorage, get_collection_name

logger = logging.getLogger(__name__)


class Indexer:
    """Orchestrates the audio indexing pipeline."""

    def __init__(
        self,
        embedder: Optional[BaseEmbedder] = None,
        milvus_host: str = "localhost",
        milvus_port: int = 19530,
        metadata_db_path: str = "metadata.db",
        collection_name: Optional[str] = None,
        verbose: bool = False,
    ):
        """Initialize the indexer.

        Args:
            embedder: The embedder to use. Defaults to YAMNet if not specified.
            milvus_host: Milvus server host.
            milvus_port: Milvus server port.
            metadata_db_path: Path to SQLite metadata database.
            collection_name: Milvus collection name. Auto-generated from model if None.
            verbose: Enable verbose output.
        """
        # Use provided embedder or default to YAMNet
        self._embedder = embedder or YAMNetEmbedder()

        # Generate collection name from model if not provided
        if collection_name is None:
            collection_name = get_collection_name(self._embedder.name)

        self._milvus = MilvusStorage(
            host=milvus_host,
            port=milvus_port,
            collection_name=collection_name,
            embedding_dim=self._embedder.get_embedding_dimension(),
        )
        self._metadata = MetadataStore(db_path=metadata_db_path)
        self._verbose = verbose

    @property
    def embedder(self) -> BaseEmbedder:
        """Get the embedder instance."""
        return self._embedder

    @property
    def collection_name(self) -> str:
        """Get the Milvus collection name."""
        return self._milvus.collection_name

    def connect(self) -> None:
        """Connect to storage backends."""
        self._milvus.connect()
        self._metadata.connect()

    def disconnect(self) -> None:
        """Disconnect from storage backends."""
        self._milvus.disconnect()
        self._metadata.disconnect()

    def __enter__(self) -> "Indexer":
        """Context manager entry."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.disconnect()

    def index_file(
        self,
        audio_file: AudioFile,
        force: bool = False,
        step_callback: Optional[Callable[[str], None]] = None,
    ) -> tuple[Optional[int], int, Optional[dict]]:
        """Index a single audio file.

        Args:
            audio_file: Audio file to index.
            force: If True, re-index even if file already exists.
            step_callback: Optional callback called with step name.

        Returns:
            Tuple of (song_id, embedding_count, timing_info).
            song_id is None if skipped. timing_info contains per-step timings.
        """
        def report_step(step: str):
            if step_callback:
                step_callback(step)

        # Check if already indexed
        existing = self._metadata.get_song_by_filename(audio_file.filename)
        if existing and not force:
            return None, 0, None

        timing = {
            "total": 0.0,
            "load_preprocess": 0.0,
            "embedding": 0.0,
            "storage": 0.0,
        }
        total_start = time.perf_counter()

        # If force re-indexing, delete existing embeddings but keep metadata
        if existing and force:
            self._milvus.delete_song_embeddings(existing.id)

        # Load and preprocess audio
        report_step("Loading & preprocessing audio...")
        step_start = time.perf_counter()
        audio = preprocess_audio(
            audio_file.path,
            target_sr=self._embedder.expected_sample_rate,
        )
        timing["load_preprocess"] = time.perf_counter() - step_start

        # Generate embeddings
        report_step(f"Running through {self._embedder.name}...")
        step_start = time.perf_counter()
        segments = self._embedder.extract_embeddings(
            audio,
            sample_rate=self._embedder.expected_sample_rate,
        )
        timing["embedding"] = time.perf_counter() - step_start
        report_step(f"Generated {len(segments)} embeddings")

        # Store or reuse metadata
        report_step("Storing in database...")
        step_start = time.perf_counter()
        if existing:
            # Reuse existing song ID
            song_id = existing.id
            # Update duration if it wasn't stored before
            if existing.duration is None and audio_file.duration is not None:
                self._metadata.update_song_duration(song_id, audio_file.duration)
        else:
            # Create new metadata entry
            song = Song(
                id=None,
                title=audio_file.title,
                artist=audio_file.artist,
                filename=audio_file.filename,
                duration=audio_file.duration,
            )
            song_id = self._metadata.add_song(song)

        # Store embeddings
        timestamps = [seg.timestamp for seg in segments]
        embeddings = [seg.embedding for seg in segments]
        self._milvus.insert_embeddings(song_id, timestamps, embeddings)
        timing["storage"] = time.perf_counter() - step_start

        timing["total"] = time.perf_counter() - total_start

        return song_id, len(segments), timing

    def index_directory(
        self,
        directory: str | Path,
        force: bool = False,
        progress_callback: Optional[Callable[[AudioFile, int, int], None]] = None,
        use_progress_tracking: bool = False,
        flush_interval: int = 10,
    ) -> dict:
        """Index all audio files in a directory.

        Args:
            directory: Directory containing audio files.
            force: If True, re-index existing files.
            progress_callback: Optional callback for progress updates.
                Called with (audio_file, current_index, total_count).
            use_progress_tracking: If True, update global progress state.
            flush_interval: Number of files to process before flushing to Milvus.
                Set to 0 to disable periodic flushing (flush only at end).

        Returns:
            Dictionary with indexing statistics.
        """
        directory = Path(directory)

        if use_progress_tracking:
            reset_progress()
            update_progress(
                status=IndexingStatus.SCANNING,
                directory=str(directory),
                started_at=datetime.now(),
            )

        # Collect all audio files first
        if self._verbose:
            print(f"Scanning {directory} for audio files...")
            print(f"Using embedder: {self._embedder.name} ({self._embedder.get_embedding_dimension()}d)")
            print(f"Collection: {self._milvus.collection_name}")

        audio_files = list(scan_audio_files(directory))
        total = len(audio_files)

        if self._verbose:
            print(f"Found {total} audio files")

        stats = {
            "total": total,
            "indexed": 0,
            "skipped": 0,
            "errors": 0,
            "error_files": [],
            "total_embeddings": 0,
            "model": self._embedder.name,
            "embedding_dim": self._embedder.get_embedding_dimension(),
            "collection": self._milvus.collection_name,
            "timing": {
                "total_time": 0.0,
                "avg_time_per_song": 0.0,
                "avg_load_preprocess": 0.0,
                "avg_embedding": 0.0,
                "avg_storage": 0.0,
                "min_time": float("inf"),
                "max_time": 0.0,
                "per_file": [],  # List of per-file timing details
            },
        }

        if use_progress_tracking:
            update_progress(
                status=IndexingStatus.INDEXING,
                total_files=total,
            )
            # Add all files to progress list
            for audio_file in audio_files:
                add_file_progress(
                    FileProgress(
                        filename=audio_file.filename,
                        title=audio_file.title,
                        artist=audio_file.artist,
                        status="pending",
                    )
                )

        files_since_flush = 0

        for i, audio_file in enumerate(tqdm(audio_files, desc="Indexing", unit="file")):
            if progress_callback:
                progress_callback(audio_file, i, total)

            if use_progress_tracking:
                update_progress(
                    processed_files=i,
                    current_file=audio_file.filename,
                    current_file_title=audio_file.title,
                    current_file_artist=audio_file.artist,
                )
                update_file_progress(audio_file.filename, status="processing")

            try:
                if self._verbose:
                    tqdm.write(f"  Processing: {audio_file.title} - {audio_file.artist}")

                # Create step callback for progress tracking
                step_callback = None
                if use_progress_tracking:
                    def step_callback(step: str):
                        update_file_progress(audio_file.filename, step=step)
                        if self._verbose:
                            tqdm.write(f"    [{step}]")

                song_id, embedding_count, timing = self.index_file(
                    audio_file, force=force, step_callback=step_callback
                )

                if song_id is not None:
                    stats["indexed"] += 1
                    stats["total_embeddings"] += embedding_count
                    files_since_flush += 1

                    # Track timing stats
                    if timing:
                        stats["timing"]["total_time"] += timing["total"]
                        stats["timing"]["avg_load_preprocess"] += timing["load_preprocess"]
                        stats["timing"]["avg_embedding"] += timing["embedding"]
                        stats["timing"]["avg_storage"] += timing["storage"]
                        stats["timing"]["min_time"] = min(stats["timing"]["min_time"], timing["total"])
                        stats["timing"]["max_time"] = max(stats["timing"]["max_time"], timing["total"])
                        stats["timing"]["per_file"].append({
                            "filename": audio_file.filename,
                            "title": audio_file.title,
                            "artist": audio_file.artist,
                            "embeddings": embedding_count,
                            **timing,
                        })

                    if use_progress_tracking:
                        update_file_progress(
                            audio_file.filename,
                            status="completed",
                            embeddings_count=embedding_count,
                        )
                        update_progress(
                            total_embeddings=stats["total_embeddings"],
                        )
                    if self._verbose:
                        time_str = f" ({timing['total']:.2f}s)" if timing else ""
                        tqdm.write(f"    -> {embedding_count} embeddings generated{time_str}")
                else:
                    stats["skipped"] += 1
                    if use_progress_tracking:
                        update_file_progress(audio_file.filename, status="skipped")
                    if self._verbose:
                        tqdm.write(f"    -> Skipped (already indexed)")

                # Periodic flush to reduce memory pressure on Milvus
                if flush_interval > 0 and files_since_flush >= flush_interval:
                    if self._verbose:
                        tqdm.write(f"    [Flushing {files_since_flush} files to Milvus...]")
                    self._milvus.flush()
                    files_since_flush = 0

            except Exception as e:
                stats["errors"] += 1
                stats["error_files"].append({
                    "file": str(audio_file.path),
                    "error": str(e),
                })
                if use_progress_tracking:
                    update_file_progress(
                        audio_file.filename, status="error", error=str(e)
                    )
                if self._verbose:
                    tqdm.write(f"    -> Error: {e}")

        # Final flush to ensure all data is persisted
        if stats["indexed"] > 0:
            if self._verbose:
                tqdm.write("Flushing final data to Milvus...")
            try:
                self._milvus.flush()
            except Exception as e:
                logger.warning(f"Final flush failed: {e}")

        # Calculate average timing stats
        if stats["indexed"] > 0:
            n = stats["indexed"]
            stats["timing"]["avg_time_per_song"] = stats["timing"]["total_time"] / n
            stats["timing"]["avg_load_preprocess"] /= n
            stats["timing"]["avg_embedding"] /= n
            stats["timing"]["avg_storage"] /= n

            if self._verbose:
                tqdm.write("\n--- Timing Summary ---")
                tqdm.write(f"  Total time: {stats['timing']['total_time']:.2f}s")
                tqdm.write(f"  Avg per song: {stats['timing']['avg_time_per_song']:.2f}s")
                tqdm.write(f"    - Load/preprocess: {stats['timing']['avg_load_preprocess']:.2f}s")
                tqdm.write(f"    - Embedding: {stats['timing']['avg_embedding']:.2f}s")
                tqdm.write(f"    - Storage: {stats['timing']['avg_storage']:.2f}s")
                tqdm.write(f"  Min/Max: {stats['timing']['min_time']:.2f}s / {stats['timing']['max_time']:.2f}s")
        else:
            # No files indexed, reset min_time from inf
            stats["timing"]["min_time"] = 0.0

        if use_progress_tracking:
            update_progress(
                status=IndexingStatus.COMPLETED,
                processed_files=total,
                current_file=None,
                current_file_title=None,
                current_file_artist=None,
                completed_at=datetime.now(),
            )

        return stats

    def get_stats(self) -> dict:
        """Get current indexing statistics.

        Returns:
            Dictionary with storage statistics.
        """
        return {
            "songs": self._metadata.get_song_count(),
            "embeddings": self._milvus.get_embedding_count(),
            "model": self._embedder.name,
            "embedding_dim": self._embedder.get_embedding_dimension(),
            "collection": self._milvus.collection_name,
        }
