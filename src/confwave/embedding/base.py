"""Base class for audio embedding models."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class EmbeddingSegment:
    """A single embedding segment with timestamp information."""

    timestamp: float  # Start time in seconds
    embedding: np.ndarray  # Embedding vector (dimension varies by model)


class BaseEmbedder(ABC):
    """Abstract base class for audio embedders."""

    @abstractmethod
    def extract_embeddings(
        self,
        audio: np.ndarray,
        sample_rate: int,
        window_seconds: float = 2.0,
        hop_seconds: float = 1.0,
    ) -> list[EmbeddingSegment]:
        """Extract embeddings from audio with overlapping windows.

        Args:
            audio: Audio array (mono, at expected sample rate).
            sample_rate: Sample rate of the audio.
            window_seconds: Duration of each window in seconds.
            hop_seconds: Hop size between windows in seconds.

        Returns:
            List of EmbeddingSegment objects, one per window.
        """
        pass

    @abstractmethod
    def get_embedding_dimension(self) -> int:
        """Return the embedding dimension for this model."""
        pass

    @property
    @abstractmethod
    def expected_sample_rate(self) -> int:
        """Return the expected sample rate for this model."""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the model name identifier."""
        pass
