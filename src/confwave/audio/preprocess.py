"""Audio preprocessing utilities."""

from pathlib import Path

import librosa
import numpy as np

# YAMNet requires 16kHz sample rate
TARGET_SAMPLE_RATE = 16000


def preprocess_audio(
    file_path: str | Path,
    target_sr: int = TARGET_SAMPLE_RATE,
    normalize: bool = True,
    target_rms: float = 0.1,
) -> np.ndarray:
    """Load and preprocess an audio file for YAMNet embedding.

    Args:
        file_path: Path to the audio file.
        target_sr: Target sample rate (default 16kHz for YAMNet).
        normalize: Whether to apply RMS normalization.
        target_rms: Target RMS level for normalization.

    Returns:
        Preprocessed audio as a 1D numpy array (mono, 16kHz, normalized).
    """
    # Load audio file with librosa (automatically converts to mono and resamples)
    audio, sr = librosa.load(file_path, sr=target_sr, mono=True)

    if normalize:
        audio = rms_normalize(audio, target_rms=target_rms)

    return audio


def rms_normalize(audio: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
    """Apply RMS normalization to audio signal.

    Args:
        audio: Input audio signal.
        target_rms: Target RMS level.

    Returns:
        Normalized audio signal.
    """
    # Calculate current RMS
    current_rms = np.sqrt(np.mean(audio**2))

    if current_rms < 1e-10:
        # Avoid division by zero for silent audio
        return audio

    # Scale to target RMS
    scaling_factor = target_rms / current_rms
    normalized = audio * scaling_factor

    # Clip to prevent clipping distortion
    normalized = np.clip(normalized, -1.0, 1.0)

    return normalized
