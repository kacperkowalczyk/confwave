"""Audio recognition service."""

import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from confwave.audio.preprocess import preprocess_audio
from confwave.embedding import BaseEmbedder, YAMNetEmbedder
from confwave.models.song import Song
from confwave.storage.metadata import MetadataStore
from confwave.storage.milvus import MilvusStorage, get_collection_name


@dataclass
class MatchedSegment:
    """Details about a single matched segment."""

    query_index: int  # Index in the query audio (0, 1, 2...)
    query_timestamp: float  # Timestamp in query audio (seconds)
    song_timestamp: float  # Matched timestamp in original song (seconds)
    distance: float  # L2 distance (lower = better match)


@dataclass
class SongMatch:
    """A single song match with score."""

    song: Song
    confidence: float
    segment_count: int
    vote_count: int


@dataclass
class RecognitionResult:
    """Result of song recognition."""

    song: Optional[Song]
    confidence: float
    matched_segments: int
    total_segments: int
    alternatives: list[SongMatch] = None
    timing: dict = field(default_factory=dict)  # embedding_ms, search_ms, total_ms
    matched_segment_details: list[MatchedSegment] = field(default_factory=list)

    @property
    def estimated_song_position(self) -> Optional[float]:
        """Estimate where in the song the recognition occurred.

        Returns the median song timestamp from matched segments,
        which represents the approximate position in the original song.
        """
        if not self.matched_segment_details:
            return None
        timestamps = sorted(seg.song_timestamp for seg in self.matched_segment_details)
        mid = len(timestamps) // 2
        if len(timestamps) % 2 == 0:
            return (timestamps[mid - 1] + timestamps[mid]) / 2
        return timestamps[mid]


class Recognizer:
    """Recognize songs from audio snippets."""

    def __init__(
        self,
        embedder: Optional[BaseEmbedder] = None,
        milvus_host: str = "localhost",
        milvus_port: int = 19530,
        metadata_db_path: str = "metadata.db",
        collection_name: Optional[str] = None,
    ):
        """Initialize the recognizer.

        Args:
            embedder: The embedder to use. Defaults to YAMNet if not specified.
            milvus_host: Milvus server host.
            milvus_port: Milvus server port.
            metadata_db_path: Path to SQLite metadata database.
            collection_name: Milvus collection name. Auto-generated from model if None.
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

    def __enter__(self) -> "Recognizer":
        """Context manager entry."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.disconnect()

    def recognize_file(
        self,
        file_path: str | Path,
        top_k: int = 10,
        distance_threshold: float = 0.8,
        debug: bool = False,
    ) -> RecognitionResult:
        """Recognize a song from an audio file.

        Args:
            file_path: Path to the audio file.
            top_k: Number of candidates to consider per segment.
            distance_threshold: Maximum L2 distance to consider a match.
            debug: Print debug information.

        Returns:
            RecognitionResult with the matched song.
        """
        # Preprocess audio at the embedder's expected sample rate
        audio = preprocess_audio(
            file_path,
            target_sr=self._embedder.expected_sample_rate,
        )
        return self._recognize_audio(audio, top_k, distance_threshold, debug)

    def recognize_bytes(
        self,
        audio_data: bytes,
        top_k: int = 10,
        distance_threshold: float = 0.8,
        debug: bool = False,
    ) -> RecognitionResult:
        """Recognize a song from audio bytes.

        Args:
            audio_data: Raw audio data (WAV/WebM format).
            top_k: Number of candidates to consider per segment.
            distance_threshold: Maximum L2 distance to consider a match.
            debug: Print debug information.

        Returns:
            RecognitionResult with the matched song.
        """
        # Write to temp file for librosa to read
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_data)
            temp_path = f.name

        try:
            audio = preprocess_audio(
                temp_path,
                target_sr=self._embedder.expected_sample_rate,
            )
            return self._recognize_audio(audio, top_k, distance_threshold, debug)
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def _recognize_audio(
        self,
        audio: np.ndarray,
        top_k: int = 10,
        distance_threshold: float = 0.8,
        debug: bool = False,
    ) -> RecognitionResult:
        """Recognize a song from preprocessed audio.

        Args:
            audio: Preprocessed audio array.
            top_k: Number of candidates to consider per segment.
            distance_threshold: Maximum L2 distance to consider a match.
            debug: Print debug information.

        Returns:
            RecognitionResult with the matched song and timing info.
        """
        total_start = time.perf_counter()
        timing = {"embedding_ms": 0.0, "search_ms": 0.0, "total_ms": 0.0}

        # Generate embeddings for the query audio
        embed_start = time.perf_counter()
        segments = self._embedder.extract_embeddings(
            audio,
            sample_rate=self._embedder.expected_sample_rate,
        )
        timing["embedding_ms"] = (time.perf_counter() - embed_start) * 1000

        if debug:
            print(f"[DEBUG] Extracted {len(segments)} segments from query audio")
            print(f"[DEBUG] Using model: {self._embedder.name} ({self._embedder.get_embedding_dimension()}d)")
            print(f"[DEBUG] Collection: {self._milvus.collection_name}")

        if not segments:
            if debug:
                print("[DEBUG] No segments extracted - audio may be too short")
            timing["total_ms"] = (time.perf_counter() - total_start) * 1000
            return RecognitionResult(
                song=None,
                confidence=0.0,
                matched_segments=0,
                total_segments=0,
                timing=timing,
            )

        # Search for each segment and collect votes
        search_start = time.perf_counter()
        song_votes: Counter = Counter()
        segment_matches: dict[int, set] = {}  # song_id -> set of segment indices
        # Track detailed match info: song_id -> list of (query_idx, query_ts, song_ts, distance)
        segment_match_details: dict[int, list] = {}

        for i, segment in enumerate(segments):
            results = self._milvus.search(segment.embedding, top_k=top_k)

            if debug and results:
                candidates = [(r["song_id"], round(r["distance"], 4)) for r in results]
                print(f"[DEBUG] Segment {i}: {candidates}")

            # Vote for all candidates below threshold
            for result in results:
                if result["distance"] <= distance_threshold:
                    song_id = result["song_id"]
                    song_votes[song_id] += 1
                    if song_id not in segment_matches:
                        segment_matches[song_id] = set()
                        segment_match_details[song_id] = []
                    # Only record the first (best) match per segment per song
                    if i not in segment_matches[song_id]:
                        segment_match_details[song_id].append({
                            "query_index": i,
                            "query_timestamp": segment.timestamp,
                            "song_timestamp": result["timestamp"],
                            "distance": result["distance"],
                        })
                    segment_matches[song_id].add(i)

        timing["search_ms"] = (time.perf_counter() - search_start) * 1000

        # Show vote tallies
        if debug and song_votes:
            print(f"[DEBUG] Votes (top 10): {song_votes.most_common(10)}")
            # Also show segment coverage
            coverage = [(sid, len(segment_matches.get(sid, set()))) for sid, _ in song_votes.most_common(10)]
            print(f"[DEBUG] Segment coverage: {coverage}")

        if not song_votes:
            timing["total_ms"] = (time.perf_counter() - total_start) * 1000
            return RecognitionResult(
                song=None,
                confidence=0.0,
                matched_segments=0,
                total_segments=len(segments),
                timing=timing,
            )

        # Sort songs by segment coverage, then votes as tiebreaker
        sorted_songs = sorted(
            song_votes.keys(),
            key=lambda sid: (len(segment_matches.get(sid, set())), song_votes[sid]),
            reverse=True,
        )

        best_song_id = sorted_songs[0]
        song = self._metadata.get_song_by_id(best_song_id)

        # Confidence = proportion of segments that matched the winning song
        matched_segment_count = len(segment_matches.get(best_song_id, set()))
        confidence = matched_segment_count / len(segments)

        # Build matched segment details for the winning song
        matched_details = [
            MatchedSegment(
                query_index=m["query_index"],
                query_timestamp=m["query_timestamp"],
                song_timestamp=m["song_timestamp"],
                distance=m["distance"],
            )
            for m in segment_match_details.get(best_song_id, [])
        ]
        # Sort by query index for consistent ordering
        matched_details.sort(key=lambda x: x.query_index)

        # Build alternatives list (top 5 excluding winner)
        alternatives = []
        for alt_id in sorted_songs[1:6]:
            alt_song = self._metadata.get_song_by_id(alt_id)
            if alt_song:
                alt_segments = len(segment_matches.get(alt_id, set()))
                alternatives.append(SongMatch(
                    song=alt_song,
                    confidence=alt_segments / len(segments),
                    segment_count=alt_segments,
                    vote_count=song_votes[alt_id],
                ))

        timing["total_ms"] = (time.perf_counter() - total_start) * 1000

        return RecognitionResult(
            song=song,
            confidence=confidence,
            matched_segments=matched_segment_count,
            total_segments=len(segments),
            alternatives=alternatives,
            timing=timing,
            matched_segment_details=matched_details,
        )
