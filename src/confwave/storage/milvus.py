"""Milvus vector storage for audio embeddings."""

import logging
import time
from functools import wraps
from typing import Callable, Optional, TypeVar

import numpy as np
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)
from pymilvus.exceptions import MilvusException

logger = logging.getLogger(__name__)

T = TypeVar("T")


def with_retry(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    exponential_base: float = 2.0,
) -> Callable:
    """Decorator that retries a method on connection failures.

    Args:
        max_retries: Maximum number of retry attempts.
        base_delay: Initial delay between retries in seconds.
        max_delay: Maximum delay between retries.
        exponential_base: Base for exponential backoff.

    Returns:
        Decorated function with retry logic.
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(self: "MilvusStorage", *args, **kwargs) -> T:
            last_exception = None

            for attempt in range(max_retries + 1):
                try:
                    # Ensure we're connected before the operation
                    self._ensure_connected()
                    return func(self, *args, **kwargs)
                except (MilvusException, ValueError) as e:
                    error_msg = str(e).lower()
                    is_connection_error = (
                        "closed channel" in error_msg
                        or "connection" in error_msg
                        or "rpc" in error_msg
                        or "unavailable" in error_msg
                    )

                    if not is_connection_error or attempt >= max_retries:
                        raise

                    last_exception = e
                    delay = min(
                        base_delay * (exponential_base**attempt),
                        max_delay,
                    )
                    logger.warning(
                        f"Milvus connection error (attempt {attempt + 1}/{max_retries + 1}): {e}. "
                        f"Reconnecting in {delay:.1f}s..."
                    )
                    time.sleep(delay)

                    # Force reconnection
                    self._force_reconnect()

            raise last_exception  # type: ignore

        return wrapper

    return decorator


def get_collection_name(model_name: str) -> str:
    """Generate collection name based on model.

    Args:
        model_name: Name of the embedding model.

    Returns:
        Collection name for this model.
    """
    # Sanitize model name for Milvus (replace hyphens with underscores)
    safe_name = model_name.replace("-", "_")
    return f"song_embeddings_{safe_name}"


class MilvusStorage:
    """Store and search audio embeddings in Milvus."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 19530,
        collection_name: Optional[str] = None,
        embedding_dim: int = 1024,
    ):
        """Initialize Milvus storage.

        Args:
            host: Milvus server host.
            port: Milvus server port.
            collection_name: Name of the collection to use (auto-generated if None).
            embedding_dim: Dimension of embedding vectors.
        """
        self._host = host
        self._port = port
        self._collection_name = collection_name or "song_embeddings"
        self._embedding_dim = embedding_dim
        self._collection: Optional[Collection] = None
        self._connected = False

    @property
    def collection_name(self) -> str:
        """Return the collection name."""
        return self._collection_name

    @property
    def embedding_dim(self) -> int:
        """Return the embedding dimension."""
        return self._embedding_dim

    def connect(self) -> None:
        """Connect to Milvus server."""
        connections.connect(
            alias="default",
            host=self._host,
            port=self._port,
        )
        self._connected = True

    def disconnect(self) -> None:
        """Disconnect from Milvus server."""
        try:
            connections.disconnect(alias="default")
        except Exception:
            pass  # Ignore errors during disconnect
        self._connected = False
        self._collection = None

    def _ensure_connected(self) -> None:
        """Ensure connection is active, reconnect if needed."""
        if not self._connected:
            self.connect()

    def _force_reconnect(self) -> None:
        """Force a reconnection to Milvus."""
        logger.info("Forcing reconnection to Milvus...")
        self._collection = None  # Clear cached collection
        try:
            connections.disconnect(alias="default")
        except Exception:
            pass  # Ignore errors during disconnect
        self._connected = False
        self.connect()
        logger.info("Reconnected to Milvus successfully")

    def _create_collection(self) -> Collection:
        """Create the embeddings collection if it doesn't exist."""
        if utility.has_collection(self._collection_name):
            collection = Collection(self._collection_name)
            # Verify embedding dimension matches
            for field in collection.schema.fields:
                if field.name == "embedding":
                    if field.params.get("dim") != self._embedding_dim:
                        raise ValueError(
                            f"Collection {self._collection_name} has embedding dim "
                            f"{field.params.get('dim')}, expected {self._embedding_dim}. "
                            f"Use a different collection name or drop the existing one."
                        )
            # Load collection into memory for search/delete operations
            collection.load()
            return collection

        # Define schema
        fields = [
            FieldSchema(
                name="id",
                dtype=DataType.INT64,
                is_primary=True,
                auto_id=True,
            ),
            FieldSchema(
                name="song_id",
                dtype=DataType.INT64,
                description="Reference to song in metadata DB",
            ),
            FieldSchema(
                name="timestamp",
                dtype=DataType.FLOAT,
                description="Position in song (seconds)",
            ),
            FieldSchema(
                name="embedding",
                dtype=DataType.FLOAT_VECTOR,
                dim=self._embedding_dim,
                description="Audio embedding vector",
            ),
        ]

        schema = CollectionSchema(
            fields=fields,
            description=f"Audio embeddings ({self._embedding_dim}d) for song recognition",
        )

        collection = Collection(
            name=self._collection_name,
            schema=schema,
        )

        # Create index for similarity search
        # Use IVF_FLAT for good accuracy, adjust nlist based on expected DB size
        nlist = min(1024, max(16, self._embedding_dim * 4))
        index_params = {
            "metric_type": "L2",
            "index_type": "IVF_FLAT",
            "params": {"nlist": nlist},
        }
        collection.create_index(
            field_name="embedding",
            index_params=index_params,
        )

        # Load collection into memory
        collection.load()

        return collection

    @property
    def collection(self) -> Collection:
        """Get or create the collection."""
        if self._collection is None:
            self._collection = self._create_collection()
        return self._collection

    @with_retry(max_retries=3, base_delay=1.0)
    def insert_embeddings(
        self,
        song_id: int,
        timestamps: list[float],
        embeddings: list[np.ndarray],
        batch_size: int = 100,
    ) -> list[int]:
        """Insert embeddings for a song.

        Note: This method does NOT automatically flush. Call flush() explicitly
        after inserting multiple songs or periodically during batch operations.

        Args:
            song_id: ID of the song in metadata DB.
            timestamps: List of timestamps for each embedding.
            embeddings: List of embedding vectors.
            batch_size: Number of embeddings to insert per batch.

        Returns:
            List of inserted IDs.
        """
        if len(timestamps) != len(embeddings):
            raise ValueError("timestamps and embeddings must have same length")

        # Validate embedding dimensions
        for i, emb in enumerate(embeddings):
            if len(emb) != self._embedding_dim:
                raise ValueError(
                    f"Embedding {i} has dimension {len(emb)}, expected {self._embedding_dim}"
                )

        all_ids = []

        # Insert in batches to avoid overwhelming Milvus
        for i in range(0, len(timestamps), batch_size):
            batch_timestamps = timestamps[i : i + batch_size]
            batch_embeddings = embeddings[i : i + batch_size]

            data = [
                [song_id] * len(batch_timestamps),
                batch_timestamps,
                [emb.tolist() for emb in batch_embeddings],
            ]

            result = self.collection.insert(data)
            all_ids.extend(result.primary_keys)

        return all_ids

    @with_retry(max_retries=3, base_delay=1.0)
    def flush(self) -> None:
        """Flush pending inserts to storage.

        Call this periodically during batch operations or after completing
        a batch of inserts. Milvus will also auto-flush, but explicit flush
        ensures data durability.
        """
        self.collection.flush()

    @with_retry(max_retries=3, base_delay=1.0)
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
    ) -> list[dict]:
        """Search for similar embeddings.

        Args:
            query_embedding: Query embedding vector.
            top_k: Number of results to return.

        Returns:
            List of search results with song_id, timestamp, and distance.
        """
        if len(query_embedding) != self._embedding_dim:
            raise ValueError(
                f"Query embedding has dimension {len(query_embedding)}, "
                f"expected {self._embedding_dim}"
            )

        # Adjust nprobe based on nlist
        nprobe = min(16, max(1, self._embedding_dim // 64))
        results = self.collection.search(
            data=[query_embedding.tolist()],
            anns_field="embedding",
            param={"metric_type": "L2", "params": {"nprobe": nprobe}},
            limit=top_k,
            output_fields=["song_id", "timestamp"],
        )

        matches = []
        for hits in results:
            for hit in hits:
                matches.append({
                    "id": hit.id,
                    "song_id": hit.entity.get("song_id"),
                    "timestamp": hit.entity.get("timestamp"),
                    "distance": hit.distance,
                })

        return matches

    @with_retry(max_retries=3, base_delay=1.0)
    def delete_song_embeddings(self, song_id: int) -> None:
        """Delete all embeddings for a song.

        Args:
            song_id: ID of the song to delete embeddings for.
        """
        self.collection.delete(f"song_id == {song_id}")

    @with_retry(max_retries=3, base_delay=1.0)
    def get_embedding_count(self) -> int:
        """Get total number of embeddings in the collection."""
        return self.collection.num_entities

    @with_retry(max_retries=3, base_delay=1.0)
    def get_song_embedding_count(self, song_id: int) -> int:
        """Get number of embeddings for a specific song.

        Args:
            song_id: ID of the song.

        Returns:
            Number of embeddings for this song.
        """
        results = self.collection.query(
            expr=f"song_id == {song_id}",
            output_fields=["song_id"],
        )
        return len(results)

    def drop_collection(self) -> None:
        """Drop the entire collection."""
        if utility.has_collection(self._collection_name):
            utility.drop_collection(self._collection_name)
            self._collection = None

    @staticmethod
    def list_collections() -> list[str]:
        """List all song embedding collections.

        Returns:
            List of collection names starting with 'song_embeddings'.
        """
        all_collections = utility.list_collections()
        return [c for c in all_collections if c.startswith("song_embeddings")]
