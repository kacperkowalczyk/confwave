"""Command-line interface for ConfWave."""

import os
from pathlib import Path

import click

from confwave.embedding import get_embedder, ConformerEmbedder
from confwave.indexer import Indexer
from confwave.recognition import Recognizer


# Default weights directory (src/confwave/weights or project_root/weights)
_CLI_DIR = Path(__file__).parent  # src/confwave/
DEFAULT_WEIGHTS_DIR = _CLI_DIR / "weights" if (_CLI_DIR / "weights").exists() else _CLI_DIR.parent.parent / "weights"


def create_embedder(model: str, model_size: str, weights_dir: str, device: str | None):
    """Create an embedder based on CLI options.

    Args:
        model: Model type ("yamnet" or "conformer").
        model_size: Model size for conformer ("small", "medium", "large").
        weights_dir: Directory containing conformer weights.
        device: Device for conformer ("cpu", "cuda", "mps", or None for auto).

    Returns:
        An embedder instance.
    """
    if model == "yamnet":
        return get_embedder("yamnet")

    # Conformer model - find weights file
    weights_path = Path(weights_dir)
    if model_size == "small":
        weights_file = weights_path / "ptc_small_1_5M_weights.pth"
    elif model_size == "medium":
        weights_file = weights_path / "ptc_medium_8_8M_weights.pth"
    else:  # large
        weights_file = weights_path / "ptc_large_26_2M_weights.pth"

    if not weights_file.exists():
        raise click.ClickException(
            f"Weights file not found: {weights_file}\n"
            f"Download weights from https://zenodo.org/records/16902363 "
            f"and place them in {weights_path}"
        )

    return get_embedder(
        "conformer",
        weights_path=str(weights_file),
        model_size=model_size,
        device=device,
    )


@click.group()
@click.version_option()
def main():
    """ConfWave - Audio indexing and recognition."""
    pass


@main.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@click.option(
    "--model",
    "-m",
    type=click.Choice(["yamnet", "conformer"]),
    default="yamnet",
    help="Embedding model to use.",
    show_default=True,
)
@click.option(
    "--model-size",
    type=click.Choice(["small", "medium", "large"]),
    default="large",
    help="Model size for conformer (ignored for yamnet).",
    show_default=True,
)
@click.option(
    "--weights-dir",
    type=click.Path(exists=True, file_okay=False),
    default=str(DEFAULT_WEIGHTS_DIR),
    help="Directory containing conformer weights.",
    show_default=True,
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda", "mps"]),
    default=None,
    help="Device for conformer model (auto-detect if not specified).",
)
@click.option(
    "--force",
    "-f",
    is_flag=True,
    help="Re-index files even if they already exist in the database.",
)
@click.option(
    "--milvus-host",
    default="localhost",
    help="Milvus server host.",
    show_default=True,
)
@click.option(
    "--milvus-port",
    default=19530,
    type=int,
    help="Milvus server port.",
    show_default=True,
)
@click.option(
    "--db-path",
    default="metadata.db",
    help="Path to SQLite metadata database.",
    show_default=True,
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="Show detailed progress for each file.",
)
def index(
    directory: str,
    model: str,
    model_size: str,
    weights_dir: str,
    device: str | None,
    force: bool,
    milvus_host: str,
    milvus_port: int,
    db_path: str,
    verbose: bool,
):
    """Index audio files from a directory.

    DIRECTORY is the path to a folder containing MP3/FLAC files.

    Examples:

        # Index with YAMNet (default)
        confwave index ./music

        # Index with Conformer large model
        confwave index ./music --model conformer

        # Index with Conformer small model
        confwave index ./music --model conformer --model-size small

        # Compare all models (run separately)
        confwave index ./music --model yamnet
        confwave index ./music --model conformer --model-size small
        confwave index ./music --model conformer --model-size medium
        confwave index ./music --model conformer --model-size large
    """
    click.echo(f"Indexing audio files from: {directory}")

    try:
        embedder = create_embedder(model, model_size, weights_dir, device)
        click.echo(f"Using model: {embedder.name} ({embedder.get_embedding_dimension()}d)")

        with Indexer(
            embedder=embedder,
            milvus_host=milvus_host,
            milvus_port=milvus_port,
            metadata_db_path=db_path,
            verbose=verbose,
        ) as indexer:
            click.echo(f"Collection: {indexer.collection_name}")
            click.echo()

            stats = indexer.index_directory(directory, force=force)

            click.echo()
            click.echo("Indexing complete!")
            click.echo(f"  Model: {stats['model']}")
            click.echo(f"  Collection: {stats['collection']}")
            click.echo(f"  Total files found: {stats['total']}")
            click.echo(f"  Indexed: {stats['indexed']}")
            click.echo(f"  Skipped (already indexed): {stats['skipped']}")
            click.echo(f"  Errors: {stats['errors']}")
            click.echo(f"  Total embeddings: {stats['total_embeddings']}")

            if stats["error_files"]:
                click.echo()
                click.echo("Files with errors:")
                for error_info in stats["error_files"]:
                    click.echo(f"  - {error_info['file']}: {error_info['error']}")

    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


@main.command()
@click.argument("audio_file", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--model",
    "-m",
    type=click.Choice(["yamnet", "conformer"]),
    default="yamnet",
    help="Embedding model to use.",
    show_default=True,
)
@click.option(
    "--model-size",
    type=click.Choice(["small", "medium", "large"]),
    default="large",
    help="Model size for conformer (ignored for yamnet).",
    show_default=True,
)
@click.option(
    "--weights-dir",
    type=click.Path(exists=True, file_okay=False),
    default=str(DEFAULT_WEIGHTS_DIR),
    help="Directory containing conformer weights.",
    show_default=True,
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda", "mps"]),
    default=None,
    help="Device for conformer model (auto-detect if not specified).",
)
@click.option(
    "--milvus-host",
    default="localhost",
    help="Milvus server host.",
    show_default=True,
)
@click.option(
    "--milvus-port",
    default=19530,
    type=int,
    help="Milvus server port.",
    show_default=True,
)
@click.option(
    "--db-path",
    default="metadata.db",
    help="Path to SQLite metadata database.",
    show_default=True,
)
@click.option(
    "--threshold",
    "-t",
    default=0.8,
    type=float,
    help="Distance threshold for matching.",
    show_default=True,
)
@click.option(
    "--debug",
    "-d",
    is_flag=True,
    help="Show debug information.",
)
def recognize(
    audio_file: str,
    model: str,
    model_size: str,
    weights_dir: str,
    device: str | None,
    milvus_host: str,
    milvus_port: int,
    db_path: str,
    threshold: float,
    debug: bool,
):
    """Recognize a song from an audio file.

    AUDIO_FILE is the path to an audio file to recognize.

    Examples:

        # Recognize with YAMNet
        confwave recognize sample.wav

        # Recognize with Conformer
        confwave recognize sample.wav --model conformer

        # Test all models
        confwave recognize sample.wav --model yamnet
        confwave recognize sample.wav --model conformer --model-size small
        confwave recognize sample.wav --model conformer --model-size medium
        confwave recognize sample.wav --model conformer --model-size large
    """
    try:
        embedder = create_embedder(model, model_size, weights_dir, device)

        with Recognizer(
            embedder=embedder,
            milvus_host=milvus_host,
            milvus_port=milvus_port,
            metadata_db_path=db_path,
        ) as recognizer:
            result = recognizer.recognize_file(
                audio_file,
                distance_threshold=threshold,
                debug=debug,
            )

            click.echo()
            if result.song:
                click.echo(f"Match found: {result.song.title} - {result.song.artist}")
                click.echo(f"  Confidence: {result.confidence:.1%}")
                click.echo(f"  Matched segments: {result.matched_segments}/{result.total_segments}")
                click.echo(f"  Model: {embedder.name}")

                if result.alternatives:
                    click.echo()
                    click.echo("Alternatives:")
                    for alt in result.alternatives:
                        click.echo(
                            f"  - {alt.song.title} - {alt.song.artist} "
                            f"({alt.confidence:.1%}, {alt.segment_count} segments)"
                        )
            else:
                click.echo("No match found")
                click.echo(f"  Total segments analyzed: {result.total_segments}")
                click.echo(f"  Model: {embedder.name}")

    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


@main.command()
@click.option(
    "--model",
    "-m",
    type=click.Choice(["yamnet", "conformer", "all"]),
    default="all",
    help="Model to show stats for.",
    show_default=True,
)
@click.option(
    "--model-size",
    type=click.Choice(["small", "medium", "large"]),
    default="large",
    help="Model size for conformer (ignored for yamnet or all).",
    show_default=True,
)
@click.option(
    "--weights-dir",
    type=click.Path(file_okay=False),
    default=str(DEFAULT_WEIGHTS_DIR),
    help="Directory containing conformer weights.",
    show_default=True,
)
@click.option(
    "--milvus-host",
    default="localhost",
    help="Milvus server host.",
    show_default=True,
)
@click.option(
    "--milvus-port",
    default=19530,
    type=int,
    help="Milvus server port.",
    show_default=True,
)
@click.option(
    "--db-path",
    default="metadata.db",
    help="Path to SQLite metadata database.",
    show_default=True,
)
def stats(
    model: str,
    model_size: str,
    weights_dir: str,
    milvus_host: str,
    milvus_port: int,
    db_path: str,
):
    """Show indexing statistics for each model."""
    from confwave.storage.milvus import MilvusStorage, get_collection_name

    try:
        if model == "all":
            # Show stats for all available models
            models_to_check = [
                ("yamnet", None),
                ("conformer-small", "small"),
                ("conformer-medium", "medium"),
                ("conformer-large", "large"),
            ]

            click.echo("Index Statistics (all models):")
            click.echo()

            for model_name, size in models_to_check:
                collection_name = get_collection_name(model_name)
                try:
                    if model_name == "yamnet":
                        embedder = get_embedder("yamnet")
                    else:
                        # Try to create conformer embedder to get the right dimension
                        weights_path = Path(weights_dir)
                        if size == "small":
                            dim = 128
                        elif size == "medium":
                            dim = 128
                        else:
                            dim = 128

                    storage = MilvusStorage(
                        host=milvus_host,
                        port=milvus_port,
                        collection_name=collection_name,
                        embedding_dim=128 if "conformer" in model_name else 1024,
                    )
                    storage.connect()
                    try:
                        count = storage.get_embedding_count()
                        dim = storage.embedding_dim
                        click.echo(f"  {model_name}:")
                        click.echo(f"    Collection: {collection_name}")
                        click.echo(f"    Embeddings: {count}")
                        click.echo(f"    Dimension: {dim}")
                        click.echo()
                    except Exception:
                        click.echo(f"  {model_name}: (no data)")
                        click.echo()
                    finally:
                        storage.disconnect()
                except Exception:
                    click.echo(f"  {model_name}: (not indexed)")
                    click.echo()
        else:
            # Show stats for specific model
            embedder = create_embedder(
                model,
                model_size,
                weights_dir,
                device=None,
            )

            with Indexer(
                embedder=embedder,
                milvus_host=milvus_host,
                milvus_port=milvus_port,
                metadata_db_path=db_path,
            ) as indexer:
                stats = indexer.get_stats()

                click.echo("Index Statistics:")
                click.echo(f"  Model: {stats['model']}")
                click.echo(f"  Collection: {stats['collection']}")
                click.echo(f"  Embedding dimension: {stats['embedding_dim']}")
                click.echo(f"  Songs indexed: {stats['songs']}")
                click.echo(f"  Total embeddings: {stats['embeddings']}")

    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


@main.command()
@click.option(
    "--model",
    "-m",
    type=click.Choice(["yamnet", "conformer-small", "conformer-medium", "conformer-large", "all"]),
    default="all",
    help="Model collection(s) to clear.",
    show_default=True,
)
@click.option(
    "--vectors/--no-vectors",
    default=True,
    help="Clear vector embeddings in Milvus.",
    show_default=True,
)
@click.option(
    "--metadata/--no-metadata",
    default=True,
    help="Clear song metadata in SQLite.",
    show_default=True,
)
@click.option(
    "--milvus-host",
    default="localhost",
    help="Milvus server host.",
    show_default=True,
)
@click.option(
    "--milvus-port",
    default=19530,
    type=int,
    help="Milvus server port.",
    show_default=True,
)
@click.option(
    "--db-path",
    default="metadata.db",
    help="Path to SQLite metadata database.",
    show_default=True,
)
@click.option(
    "--yes",
    "-y",
    is_flag=True,
    help="Skip confirmation prompt.",
)
def clear(
    model: str,
    vectors: bool,
    metadata: bool,
    milvus_host: str,
    milvus_port: int,
    db_path: str,
    yes: bool,
):
    """Clear indexed data for clean benchmark runs.

    This command removes vector embeddings from Milvus and/or song metadata
    from the SQLite database. Useful for resetting the system before running
    benchmarks or re-indexing.

    Examples:

        # Clear everything (all models and metadata)
        confwave clear

        # Clear only YAMNet embeddings
        confwave clear --model yamnet --no-metadata

        # Clear only metadata (keep vectors)
        confwave clear --no-vectors

        # Clear specific model without confirmation
        confwave clear --model conformer-large -y
    """
    from confwave.storage.milvus import MilvusStorage, get_collection_name
    from confwave.storage.metadata import MetadataStore

    if not vectors and not metadata:
        click.echo("Nothing to clear. Specify --vectors and/or --metadata.")
        return

    # Determine which collections to clear
    if model == "all":
        models_to_clear = ["yamnet", "conformer-small", "conformer-medium", "conformer-large"]
    else:
        models_to_clear = [model]

    # Show what will be cleared
    click.echo("The following data will be cleared:")
    click.echo()

    if vectors:
        click.echo("  Vector collections:")
        for m in models_to_clear:
            click.echo(f"    - {get_collection_name(m)}")

    if metadata:
        click.echo(f"  Metadata database: {db_path}")

    click.echo()

    # Confirm unless --yes flag is set
    if not yes:
        if not click.confirm("Are you sure you want to proceed?"):
            click.echo("Aborted.")
            return

    click.echo()

    # Clear vector collections
    if vectors:
        click.echo("Clearing vector collections...")
        try:
            # Connect to Milvus once
            from pymilvus import connections
            connections.connect(alias="default", host=milvus_host, port=milvus_port)

            for m in models_to_clear:
                collection_name = get_collection_name(m)
                try:
                    storage = MilvusStorage(
                        host=milvus_host,
                        port=milvus_port,
                        collection_name=collection_name,
                        embedding_dim=128 if "conformer" in m else 1024,
                    )
                    storage.drop_collection()
                    click.echo(f"  Dropped: {collection_name}")
                except Exception as e:
                    click.echo(f"  Skipped {collection_name}: {e}")

            connections.disconnect(alias="default")
        except Exception as e:
            click.echo(f"  Error connecting to Milvus: {e}", err=True)

    # Clear metadata
    if metadata:
        click.echo("Clearing metadata database...")
        try:
            store = MetadataStore(db_path)
            store.connect()
            count = store.clear_all()
            store.disconnect()
            click.echo(f"  Deleted {count} song records from {db_path}")
        except Exception as e:
            click.echo(f"  Error clearing metadata: {e}", err=True)

    click.echo()
    click.echo("Clear complete!")


@main.command()
@click.option(
    "--host",
    default="0.0.0.0",
    help="Host to bind the server to.",
    show_default=True,
)
@click.option(
    "--port",
    "-p",
    default=8000,
    type=int,
    help="Port to run the server on.",
    show_default=True,
)
@click.option(
    "--model",
    "-m",
    type=click.Choice(["yamnet", "conformer"]),
    default="yamnet",
    help="Embedding model to use.",
    show_default=True,
)
@click.option(
    "--model-size",
    type=click.Choice(["small", "medium", "large"]),
    default="large",
    help="Model size for conformer (ignored for yamnet).",
    show_default=True,
)
@click.option(
    "--weights-dir",
    type=click.Path(exists=True, file_okay=False),
    default=str(DEFAULT_WEIGHTS_DIR),
    help="Directory containing conformer weights.",
    show_default=True,
)
@click.option(
    "--milvus-host",
    default="localhost",
    help="Milvus server host.",
    show_default=True,
)
@click.option(
    "--milvus-port",
    default=19530,
    type=int,
    help="Milvus server port.",
    show_default=True,
)
@click.option(
    "--db-path",
    default="metadata.db",
    help="Path to SQLite metadata database.",
    show_default=True,
)
@click.option(
    "--reload",
    is_flag=True,
    help="Enable auto-reload for development.",
)
def serve(
    host: str,
    port: int,
    model: str,
    model_size: str,
    weights_dir: str,
    milvus_host: str,
    milvus_port: int,
    db_path: str,
    reload: bool,
):
    """Start the web UI server for audio recognition."""
    import uvicorn

    # Set environment variables for the server
    os.environ["MILVUS_HOST"] = milvus_host
    os.environ["MILVUS_PORT"] = str(milvus_port)
    os.environ["METADATA_DB"] = db_path
    os.environ["MODEL_TYPE"] = model
    os.environ["MODEL_SIZE"] = model_size
    os.environ["WEIGHTS_DIR"] = weights_dir

    click.echo(f"Starting ConfWave server at http://{host}:{port}")
    click.echo(f"  Model: {model}" + (f" ({model_size})" if model == "conformer" else ""))
    click.echo(f"  Milvus: {milvus_host}:{milvus_port}")
    click.echo(f"  Database: {db_path}")
    click.echo()

    uvicorn.run(
        "confwave.server:app",
        host=host,
        port=port,
        reload=reload,
    )


if __name__ == "__main__":
    main()
