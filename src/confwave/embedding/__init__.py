"""Audio embedding generation using various models."""

from .base import BaseEmbedder, EmbeddingSegment
from .yamnet import YAMNetEmbedder
from .conformer import ConformerEmbedder, MODEL_PARAMETERS, ModelSize

__all__ = [
    "BaseEmbedder",
    "EmbeddingSegment",
    "YAMNetEmbedder",
    "ConformerEmbedder",
    "MODEL_PARAMETERS",
    "ModelSize",
]


def get_embedder(
    model_type: str,
    weights_path: str | None = None,
    model_size: str = "large",
    device: str | None = None,
) -> BaseEmbedder:
    """Factory function to create an embedder by type.

    Args:
        model_type: Type of embedder - "yamnet" or "conformer".
        weights_path: Path to weights (required for conformer).
        model_size: Model size for conformer - "small", "medium", or "large".
        device: Device to run on (conformer only).

    Returns:
        An embedder instance.

    Raises:
        ValueError: If model_type is unknown or required args are missing.
    """
    if model_type == "yamnet":
        return YAMNetEmbedder()
    elif model_type == "conformer":
        if weights_path is None:
            raise ValueError("weights_path is required for conformer embedder")
        return ConformerEmbedder(
            weights_path=weights_path,
            model_size=model_size,  # type: ignore
            device=device,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}. Use 'yamnet' or 'conformer'.")
