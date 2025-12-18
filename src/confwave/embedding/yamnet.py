"""YAMNet-based audio embedding generation."""

from typing import Optional

import numpy as np
import tensorflow as tf
import tensorflow_hub as hub

from .base import BaseEmbedder, EmbeddingSegment

# YAMNet model URL
YAMNET_MODEL_URL = "https://tfhub.dev/google/yamnet/1"

# YAMNet parameters
YAMNET_SAMPLE_RATE = 16000
YAMNET_EMBEDDING_DIM = 1024


class YAMNetEmbedder(BaseEmbedder):
    """Generate audio embeddings using YAMNet model.

    YAMNet is a general-purpose audio classifier that produces 1024-dimensional
    embeddings. While not specifically trained for music fingerprinting, it
    provides good audio representations.
    """

    def __init__(self, model_url: str = YAMNET_MODEL_URL):
        """Initialize the YAMNet embedder.

        Args:
            model_url: URL or path to the YAMNet model.
        """
        self._model: Optional[hub.KerasLayer] = None
        self._model_url = model_url

    @property
    def model(self) -> hub.KerasLayer:
        """Lazy-load the YAMNet model."""
        if self._model is None:
            self._model = hub.load(self._model_url)
        return self._model

    @property
    def expected_sample_rate(self) -> int:
        """Return the expected sample rate (16kHz)."""
        return YAMNET_SAMPLE_RATE

    @property
    def name(self) -> str:
        """Return the model name."""
        return "yamnet"

    def get_embedding_dimension(self) -> int:
        """Return the embedding dimension (1024 for YAMNet)."""
        return YAMNET_EMBEDDING_DIM

    def extract_embeddings(
        self,
        audio: np.ndarray,
        sample_rate: int = YAMNET_SAMPLE_RATE,
        window_seconds: float = 2.0,
        hop_seconds: float = 1.0,
    ) -> list[EmbeddingSegment]:
        """Extract embeddings with overlapping windows (Google Now Playing style).

        Uses 2-second windows with 1-second hop (50% overlap) to generate
        more robust embeddings for audio recognition.

        Args:
            audio: Preprocessed audio array (16kHz mono).
            sample_rate: Sample rate of the audio (should be 16kHz).
            window_seconds: Duration of each window in seconds.
            hop_seconds: Hop size between windows in seconds.

        Returns:
            List of EmbeddingSegment objects, one per window.
        """
        if sample_rate != YAMNET_SAMPLE_RATE:
            raise ValueError(
                f"YAMNet requires {YAMNET_SAMPLE_RATE}Hz audio, got {sample_rate}Hz"
            )

        # Ensure audio is float32
        audio = audio.astype(np.float32)

        window_samples = int(window_seconds * sample_rate)
        hop_samples = int(hop_seconds * sample_rate)

        segments = []
        for start in range(0, len(audio) - window_samples + 1, hop_samples):
            chunk = audio[start : start + window_samples]

            # Run YAMNet on this chunk
            _, embeddings, _ = self.model(chunk)

            # Average pool all embeddings from this window into single embedding
            pooled = np.mean(embeddings.numpy(), axis=0)

            # Normalize to unit length for consistent L2 distances
            norm = np.linalg.norm(pooled)
            if norm > 0:
                pooled = pooled / norm

            segments.append(
                EmbeddingSegment(
                    timestamp=start / sample_rate,
                    embedding=pooled,
                )
            )

        return segments
