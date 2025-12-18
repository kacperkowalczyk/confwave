"""Pretrained Conformer audio embedding generation.

Based on the paper "Pretrained Conformers for Audio Fingerprinting and Retrieval"
(arXiv:2508.11609) by Altwlkany et al.

This model produces 128-dimensional embeddings optimized for music fingerprinting,
trained with contrastive learning on music datasets.
"""

from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchaudio.models import Conformer
import torchaudio.transforms as T

from .base import BaseEmbedder, EmbeddingSegment

# Conformer parameters
CONFORMER_SAMPLE_RATE = 16000
CONFORMER_EMBEDDING_DIM = 128

# Model configurations from the paper
MODEL_PARAMETERS = {
    "small": {
        "num_timestamps_per_input": 376,
        "input_dim": 80,
        "encoder_dim": 256,
        "num_layers": 2,
        "num_heads": 4,
        "conv_kernel": 5,
        "dropout": 0.5,
        "embedding_dim": 128,
    },
    "medium": {
        "num_timestamps_per_input": 376,
        "input_dim": 80,
        "encoder_dim": 512,
        "num_layers": 3,
        "num_heads": 8,
        "conv_kernel": 5,
        "dropout": 0.5,
        "embedding_dim": 128,
    },
    "large": {
        "num_timestamps_per_input": 376,
        "input_dim": 96,
        "encoder_dim": 768,
        "num_layers": 4,
        "num_heads": 12,
        "conv_kernel": 5,
        "dropout": 0.5,
        "embedding_dim": 128,
    },
}

ModelSize = Literal["small", "medium", "large"]


class PretrainedConformerModel(nn.Module):
    """Conformer model for audio fingerprinting.

    Architecture from arXiv:2508.11609.
    """

    def __init__(
        self,
        device: str | torch.device,
        num_timestamps_per_input: int,
        input_dim: int,
        encoder_dim: int,
        num_layers: int,
        num_heads: int,
        conv_kernel: int,
        dropout: float,
        embedding_dim: int,
    ):
        super().__init__()
        self.device = device
        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, encoder_dim),
        )
        self.conformer = Conformer(
            input_dim=encoder_dim,
            num_heads=num_heads,
            ffn_dim=encoder_dim,
            num_layers=num_layers,
            depthwise_conv_kernel_size=conv_kernel,
            dropout=dropout,
            use_group_norm=True,
            convolution_first=False,
        )
        self.pooling = nn.AdaptiveAvgPool1d(1)
        self.projector = nn.Sequential(
            nn.Linear(encoder_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
        self.num_timestamps_per_input = num_timestamps_per_input

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.squeeze(x, 1)
        x = torch.swapaxes(x, 1, 2)
        x = self.input_proj(x)
        x = F.relu(x)
        lengths = self.num_timestamps_per_input * torch.ones(x.shape[0])
        lengths = lengths.to(self.device)
        x, _ = self.conformer(x, lengths)
        x = self.pooling(x.transpose(1, 2)).squeeze(-1)
        x = self.projector(x)
        x = F.normalize(x, p=2, dim=1)
        return x


class ConformerEmbedder(BaseEmbedder):
    """Generate audio embeddings using Pretrained Conformer model.

    This model produces 128-dimensional embeddings trained specifically for
    music fingerprinting using contrastive learning. It achieves state-of-the-art
    results with only 3 seconds of audio.

    Reference: arXiv:2508.11609 "Pretrained Conformers for Audio Fingerprinting"
    """

    def __init__(
        self,
        weights_path: str | Path,
        model_size: ModelSize = "large",
        device: Optional[str] = None,
    ):
        """Initialize the Conformer embedder.

        Args:
            weights_path: Path to the pretrained weights file (.pth).
            model_size: Model size - "small" (1.5M), "medium" (8.8M), or "large" (26.2M).
            device: Device to run on ("cpu", "cuda", "mps"). Auto-detected if None.
        """
        self._weights_path = Path(weights_path)
        self._model_size = model_size
        self._model: Optional[PretrainedConformerModel] = None
        self._mel_transform: Optional[T.MelSpectrogram] = None
        self._db_transform: Optional[T.AmplitudeToDB] = None

        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                self._device = "cuda"
            elif torch.backends.mps.is_available():
                self._device = "mps"
            else:
                self._device = "cpu"
        else:
            self._device = device

    def _load_model(self) -> None:
        """Load the model and transforms."""
        params = MODEL_PARAMETERS[self._model_size]

        # Create model
        self._model = PretrainedConformerModel(
            device=self._device,
            **params,
        )

        # Load weights
        state = torch.load(self._weights_path, map_location=self._device, weights_only=True)
        self._model.load_state_dict(state, strict=True)
        self._model.eval()
        self._model.to(self._device)

        # Create mel spectrogram transform
        self._mel_transform = T.MelSpectrogram(
            sample_rate=CONFORMER_SAMPLE_RATE,
            n_fft=1024,
            hop_length=128,
            n_mels=params["input_dim"],
        )
        self._mel_transform.to(self._device)

        # Create dB transform
        self._db_transform = T.AmplitudeToDB()
        self._db_transform.to(self._device)

    @property
    def model(self) -> PretrainedConformerModel:
        """Lazy-load the model."""
        if self._model is None:
            self._load_model()
        return self._model

    @property
    def mel_transform(self) -> T.MelSpectrogram:
        """Get mel spectrogram transform (loads model if needed)."""
        if self._mel_transform is None:
            self._load_model()
        return self._mel_transform

    @property
    def db_transform(self) -> T.AmplitudeToDB:
        """Get dB transform (loads model if needed)."""
        if self._db_transform is None:
            self._load_model()
        return self._db_transform

    @property
    def expected_sample_rate(self) -> int:
        """Return the expected sample rate (16kHz)."""
        return CONFORMER_SAMPLE_RATE

    @property
    def name(self) -> str:
        """Return the model name."""
        return f"conformer-{self._model_size}"

    def get_embedding_dimension(self) -> int:
        """Return the embedding dimension (128 for Conformer)."""
        return CONFORMER_EMBEDDING_DIM

    def extract_embeddings(
        self,
        audio: np.ndarray,
        sample_rate: int = CONFORMER_SAMPLE_RATE,
        window_seconds: float = 3.0,
        hop_seconds: float = 1.0,
    ) -> list[EmbeddingSegment]:
        """Extract embeddings with overlapping windows.

        The Conformer model is optimized for 3-second audio segments.

        Args:
            audio: Preprocessed audio array (16kHz mono).
            sample_rate: Sample rate of the audio (should be 16kHz).
            window_seconds: Duration of each window in seconds (default 3.0).
            hop_seconds: Hop size between windows in seconds.

        Returns:
            List of EmbeddingSegment objects, one per window.
        """
        if sample_rate != CONFORMER_SAMPLE_RATE:
            raise ValueError(
                f"Conformer requires {CONFORMER_SAMPLE_RATE}Hz audio, got {sample_rate}Hz"
            )

        # Convert to tensor
        audio_tensor = torch.from_numpy(audio.astype(np.float32))

        window_samples = int(window_seconds * sample_rate)
        hop_samples = int(hop_seconds * sample_rate)

        segments = []
        chunks = []
        timestamps = []

        # Collect all chunks
        for start in range(0, len(audio) - window_samples + 1, hop_samples):
            chunk = audio_tensor[start : start + window_samples]
            chunks.append(chunk)
            timestamps.append(start / sample_rate)

        if not chunks:
            return segments

        # Process in batches for efficiency
        batch_size = 32
        for batch_start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[batch_start : batch_start + batch_size]
            batch_timestamps = timestamps[batch_start : batch_start + batch_size]

            # Stack into batch [B, samples]
            batch_tensor = torch.stack(batch_chunks, dim=0)
            # Add channel dimension [B, 1, samples]
            batch_tensor = batch_tensor.unsqueeze(1)
            batch_tensor = batch_tensor.to(self._device)

            # Compute mel spectrogram
            mel_spec = self.mel_transform(batch_tensor)
            mel_db = self.db_transform(mel_spec)

            # Get embeddings
            with torch.no_grad():
                embeddings = self.model(mel_db).cpu().numpy()

            # Create segments
            for i, (timestamp, embedding) in enumerate(zip(batch_timestamps, embeddings)):
                segments.append(
                    EmbeddingSegment(
                        timestamp=timestamp,
                        embedding=embedding,
                    )
                )

        return segments
