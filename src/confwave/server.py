"""FastAPI server for audio recognition."""

import asyncio
import json
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from confwave.embedding import get_embedder, ConformerEmbedder, YAMNetEmbedder
from confwave.indexer import Indexer
from confwave.progress import (
    IndexingStatus,
    get_progress,
    subscribe,
    unsubscribe,
)
from confwave.recognition import Recognizer
from confwave.storage.milvus import get_collection_name

# Configuration from environment
MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = int(os.getenv("MILVUS_PORT", "19530"))
METADATA_DB = os.getenv("METADATA_DB", "metadata.db")
MODEL_TYPE = os.getenv("MODEL_TYPE", "yamnet")
MODEL_SIZE = os.getenv("MODEL_SIZE", "large")
# Default weights directory (src/confwave/weights or project_root/weights)
_SERVER_DIR = Path(__file__).parent  # src/confwave/
_DEFAULT_WEIGHTS = _SERVER_DIR / "weights" if (_SERVER_DIR / "weights").exists() else _SERVER_DIR.parent.parent / "weights"
WEIGHTS_DIR = os.getenv("WEIGHTS_DIR", str(_DEFAULT_WEIGHTS))

# Global instances
_recognizer: Optional[Recognizer] = None
_indexer: Optional[Indexer] = None
_indexing_thread: Optional[threading.Thread] = None

# Model configurations for benchmarking
MODEL_CONFIGS = [
    {"name": "yamnet", "type": "yamnet", "size": None, "dim": 1024},
    {"name": "conformer-small", "type": "conformer", "size": "small", "dim": 128},
    {"name": "conformer-medium", "type": "conformer", "size": "medium", "dim": 128},
    {"name": "conformer-large", "type": "conformer", "size": "large", "dim": 128},
]


def get_weights_path(model_size: str) -> Path:
    """Get the weights path for a conformer model size."""
    weights_dir = Path(WEIGHTS_DIR)
    if model_size == "small":
        return weights_dir / "ptc_small_1_5M_weights.pth"
    elif model_size == "medium":
        return weights_dir / "ptc_medium_8_8M_weights.pth"
    else:
        return weights_dir / "ptc_large_26_2M_weights.pth"


def create_embedder_for_model(config: dict):
    """Create an embedder for a model configuration."""
    if config["type"] == "yamnet":
        return get_embedder("yamnet")
    else:
        weights_path = get_weights_path(config["size"])
        if not weights_path.exists():
            return None
        return get_embedder("conformer", weights_path=str(weights_path), model_size=config["size"])


class MatchedSegmentResponse(BaseModel):
    """Details about a matched audio segment."""
    query_index: int  # Segment index in the query audio
    query_timestamp: float  # Time in query audio (seconds)
    song_timestamp: float  # Matched position in original song (seconds)
    distance: float  # L2 distance (lower = better match)


class AlternativeMatch(BaseModel):
    """Alternative song match."""
    song: dict
    confidence: float
    segment_count: int
    vote_count: int


class RecognitionResponse(BaseModel):
    """Response model for recognition endpoint."""
    success: bool
    song: Optional[dict] = None
    confidence: float = 0.0
    matched_segments: int = 0
    total_segments: int = 0
    message: str = ""
    alternatives: list[AlternativeMatch] = []
    model: Optional[str] = None
    embedding_time_ms: Optional[float] = None
    search_time_ms: Optional[float] = None
    # New fields for segment matching details
    matched_segment_details: list[MatchedSegmentResponse] = []
    estimated_song_position: Optional[float] = None  # Estimated position in song (seconds)
    song_position_formatted: Optional[str] = None  # Formatted as MM:SS


class ModelBenchmarkResult(BaseModel):
    """Benchmark result for a single model."""
    model: str
    available: bool
    indexed: bool
    song: Optional[dict] = None
    confidence: float = 0.0
    matched_segments: int = 0
    total_segments: int = 0
    embedding_time_ms: float = 0.0
    search_time_ms: float = 0.0
    total_time_ms: float = 0.0
    error: Optional[str] = None


class BenchmarkResponse(BaseModel):
    """Response model for benchmark endpoint."""
    success: bool
    results: list[ModelBenchmarkResult]
    message: str = ""


class IndexRequest(BaseModel):
    """Request model for indexing endpoint."""
    directory: str
    force: bool = False
    models: list[str] = ["yamnet"]  # Default to just yamnet


class IndexResponse(BaseModel):
    """Response model for indexing endpoint."""
    success: bool
    message: str


class ModelStats(BaseModel):
    """Stats for a single model."""
    model: str
    collection: str
    embedding_dim: int
    songs: int
    embeddings: int
    available: bool


class AllStatsResponse(BaseModel):
    """Response model for all stats endpoint."""
    models: list[ModelStats]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    global _recognizer, _indexer

    print("Starting ConfWave...")
    print(f"  Milvus: {MILVUS_HOST}:{MILVUS_PORT}")
    print(f"  Database: {METADATA_DB}")
    print(f"  Weights directory: {WEIGHTS_DIR}")

    # Create default embedder
    if MODEL_TYPE == "conformer":
        weights_path = get_weights_path(MODEL_SIZE)
        if weights_path.exists():
            embedder = get_embedder("conformer", weights_path=str(weights_path), model_size=MODEL_SIZE)
        else:
            print(f"Warning: Conformer weights not found at {weights_path}, falling back to YAMNet")
            embedder = get_embedder("yamnet")
    else:
        embedder = get_embedder("yamnet")

    _recognizer = Recognizer(
        embedder=embedder,
        milvus_host=MILVUS_HOST,
        milvus_port=MILVUS_PORT,
        metadata_db_path=METADATA_DB,
    )
    _recognizer.connect()

    _indexer = Indexer(
        embedder=embedder,
        milvus_host=MILVUS_HOST,
        milvus_port=MILVUS_PORT,
        metadata_db_path=METADATA_DB,
        verbose=True,
    )
    _indexer.connect()

    print(f"  Default model: {embedder.name} ({embedder.get_embedding_dimension()}d)")
    print("Server ready!")

    yield

    _recognizer.disconnect()
    _indexer.disconnect()


app = FastAPI(
    title="ConfWave",
    description="Audio recognition service with multiple embedding models",
    version="0.2.0",
    lifespan=lifespan,
)

# Mount static files
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the main web UI."""
    index_path = static_dir / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web UI not found")
    return index_path.read_text()


@app.get("/indexing", response_class=HTMLResponse)
async def indexing_page():
    """Serve the indexing progress page."""
    indexing_path = static_dir / "indexing.html"
    if not indexing_path.exists():
        raise HTTPException(status_code=404, detail="Indexing UI not found")
    return indexing_path.read_text()


@app.post("/api/recognize", response_model=RecognitionResponse)
async def recognize(
    audio: UploadFile = File(..., description="Audio file to recognize"),
    model: Optional[str] = Form(default=None, description="Model to use (yamnet, conformer-small, conformer-medium, conformer-large)"),
):
    """Recognize a song from uploaded audio.

    If no model is specified, uses the server's default model.
    Available models: yamnet, conformer-small, conformer-medium, conformer-large
    """
    try:
        audio_data = await audio.read()
        if len(audio_data) == 0:
            return RecognitionResponse(success=False, message="Empty audio file")

        # Use specified model or fall back to default
        if model is None:
            if _recognizer is None:
                raise HTTPException(status_code=503, detail="Recognizer not initialized")
            recognizer = _recognizer
            should_disconnect = False
        else:
            # Validate model name
            config = next((c for c in MODEL_CONFIGS if c["name"] == model), None)
            if config is None:
                valid_models = [c["name"] for c in MODEL_CONFIGS]
                return RecognitionResponse(
                    success=False,
                    message=f"Invalid model: {model}. Valid models: {valid_models}",
                )

            # Create embedder for requested model
            embedder = create_embedder_for_model(config)
            if embedder is None:
                return RecognitionResponse(
                    success=False,
                    message=f"Model {model} weights not found",
                )

            recognizer = Recognizer(
                embedder=embedder,
                milvus_host=MILVUS_HOST,
                milvus_port=MILVUS_PORT,
                metadata_db_path=METADATA_DB,
            )
            recognizer.connect()
            should_disconnect = True

        try:
            # Run recognition (timing is captured internally)
            result = recognizer.recognize_bytes(audio_data)

            if result.song is None:
                return RecognitionResponse(
                    success=False,
                    confidence=result.confidence,
                    matched_segments=result.matched_segments,
                    total_segments=result.total_segments,
                    message="No matching song found",
                    model=recognizer.embedder.name,
                    embedding_time_ms=round(result.timing.get("embedding_ms", 0), 2),
                    search_time_ms=round(result.timing.get("search_ms", 0), 2),
                )

            alternatives = []
            if result.alternatives:
                for alt in result.alternatives:
                    alternatives.append(AlternativeMatch(
                        song={
                            "id": alt.song.id,
                            "title": alt.song.title,
                            "artist": alt.song.artist,
                            "filename": alt.song.filename,
                        },
                        confidence=alt.confidence,
                        segment_count=alt.segment_count,
                        vote_count=alt.vote_count,
                    ))

            # Build matched segment details
            segment_details = [
                MatchedSegmentResponse(
                    query_index=seg.query_index,
                    query_timestamp=round(seg.query_timestamp, 2),
                    song_timestamp=round(seg.song_timestamp, 2),
                    distance=round(seg.distance, 4),
                )
                for seg in result.matched_segment_details
            ]

            # Calculate estimated position and format it
            estimated_pos = result.estimated_song_position
            position_formatted = None
            if estimated_pos is not None:
                minutes = int(estimated_pos // 60)
                seconds = int(estimated_pos % 60)
                position_formatted = f"{minutes}:{seconds:02d}"

            return RecognitionResponse(
                success=True,
                song={
                    "id": result.song.id,
                    "title": result.song.title,
                    "artist": result.song.artist,
                    "filename": result.song.filename,
                    "duration": result.song.duration,
                    "duration_formatted": result.song.duration_formatted,
                },
                confidence=result.confidence,
                matched_segments=result.matched_segments,
                total_segments=result.total_segments,
                message=f"Found: {result.song.title} by {result.song.artist}",
                alternatives=alternatives,
                model=recognizer.embedder.name,
                embedding_time_ms=round(result.timing.get("embedding_ms", 0), 2),
                search_time_ms=round(result.timing.get("search_ms", 0), 2),
                matched_segment_details=segment_details,
                estimated_song_position=round(estimated_pos, 2) if estimated_pos else None,
                song_position_formatted=position_formatted,
            )

        finally:
            if should_disconnect:
                recognizer.disconnect()

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/benchmark", response_model=BenchmarkResponse)
async def benchmark_recognize(
    audio: UploadFile = File(..., description="Audio file to benchmark"),
):
    """Benchmark recognition across all available models.

    Returns timing and results for each model that has indexed data.
    """
    try:
        audio_data = await audio.read()
        if len(audio_data) == 0:
            return BenchmarkResponse(success=False, results=[], message="Empty audio file")

        # Write to temp file for processing
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_data)
            temp_path = f.name

        results = []

        for config in MODEL_CONFIGS:
            model_result = ModelBenchmarkResult(
                model=config["name"],
                available=False,
                indexed=False,
            )

            try:
                # Create embedder for this model
                embedder = create_embedder_for_model(config)
                if embedder is None:
                    model_result.error = "Weights not found"
                    results.append(model_result)
                    continue

                model_result.available = True

                # Create recognizer for this model
                recognizer = Recognizer(
                    embedder=embedder,
                    milvus_host=MILVUS_HOST,
                    milvus_port=MILVUS_PORT,
                    metadata_db_path=METADATA_DB,
                )
                recognizer.connect()

                try:
                    # Check if collection has data
                    embedding_count = recognizer._milvus.get_embedding_count()
                    if embedding_count == 0:
                        model_result.error = "No indexed data"
                        results.append(model_result)
                        recognizer.disconnect()
                        continue

                    model_result.indexed = True

                    # Run recognition (timing is captured internally)
                    from confwave.audio.preprocess import preprocess_audio

                    audio_array = preprocess_audio(temp_path, target_sr=embedder.expected_sample_rate)
                    result = recognizer._recognize_audio(audio_array)

                    # Use timing from RecognitionResult
                    model_result.embedding_time_ms = round(result.timing.get("embedding_ms", 0), 2)
                    model_result.search_time_ms = round(result.timing.get("search_ms", 0), 2)
                    model_result.total_time_ms = round(result.timing.get("total_ms", 0), 2)
                    model_result.total_segments = result.total_segments
                    model_result.matched_segments = result.matched_segments
                    model_result.confidence = result.confidence

                    if result.song:
                        model_result.song = {
                            "id": result.song.id,
                            "title": result.song.title,
                            "artist": result.song.artist,
                        }

                finally:
                    recognizer.disconnect()

            except Exception as e:
                model_result.error = str(e)

            results.append(model_result)

        # Clean up temp file
        Path(temp_path).unlink(missing_ok=True)

        return BenchmarkResponse(
            success=True,
            results=results,
            message=f"Benchmarked {len([r for r in results if r.indexed])} models",
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _run_indexing(directory: str, force: bool, models: list[str]) -> None:
    """Run indexing in a background thread for multiple models."""
    from confwave.progress import update_progress

    try:
        for model_name in models:
            # Find model config
            config = next((c for c in MODEL_CONFIGS if c["name"] == model_name), None)
            if config is None:
                continue

            embedder = create_embedder_for_model(config)
            if embedder is None:
                continue

            update_progress(
                status=IndexingStatus.SCANNING,
                directory=directory,
                current_file=f"Model: {model_name}",
            )

            indexer = Indexer(
                embedder=embedder,
                milvus_host=MILVUS_HOST,
                milvus_port=MILVUS_PORT,
                metadata_db_path=METADATA_DB,
                verbose=True,
            )
            indexer.connect()

            try:
                indexer.index_directory(
                    directory,
                    force=force,
                    use_progress_tracking=True,
                )
            finally:
                indexer.disconnect()

    except Exception as e:
        update_progress(
            status=IndexingStatus.ERROR,
            error_message=str(e),
        )


@app.post("/api/index", response_model=IndexResponse)
async def start_indexing(request: IndexRequest):
    """Start indexing audio files from a directory.

    Can index with multiple models by passing model names in the 'models' list.
    Available models: yamnet, conformer-small, conformer-medium, conformer-large
    """
    global _indexing_thread

    # Check if already indexing
    progress = get_progress()
    if progress.status in (IndexingStatus.SCANNING, IndexingStatus.INDEXING):
        return IndexResponse(success=False, message="Indexing already in progress")

    # Validate directory
    directory = Path(request.directory)
    if not directory.exists():
        return IndexResponse(success=False, message=f"Directory not found: {request.directory}")

    if not directory.is_dir():
        return IndexResponse(success=False, message=f"Not a directory: {request.directory}")

    # Validate models
    valid_models = [c["name"] for c in MODEL_CONFIGS]
    invalid_models = [m for m in request.models if m not in valid_models]
    if invalid_models:
        return IndexResponse(
            success=False,
            message=f"Invalid models: {invalid_models}. Valid: {valid_models}"
        )

    # Start indexing in background thread
    _indexing_thread = threading.Thread(
        target=_run_indexing,
        args=(str(directory), request.force, request.models),
        daemon=True,
    )
    _indexing_thread.start()

    return IndexResponse(
        success=True,
        message=f"Started indexing with models: {', '.join(request.models)}",
    )


@app.get("/api/index/progress")
async def get_index_progress():
    """Get current indexing progress."""
    return get_progress().to_dict()


@app.get("/api/index/progress/stream")
async def stream_progress():
    """Stream indexing progress via Server-Sent Events."""

    async def event_generator():
        queue = subscribe()
        try:
            yield f"data: {json.dumps(get_progress().to_dict())}\n\n"

            while True:
                try:
                    progress = await asyncio.wait_for(queue.get(), timeout=1.0)
                    yield f"data: {json.dumps(progress)}\n\n"

                    if progress["status"] in ("completed", "error"):
                        break
                except asyncio.TimeoutError:
                    yield f": heartbeat\n\n"
        finally:
            unsubscribe(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/api/stats")
async def stats():
    """Get index statistics for default model."""
    if _indexer is None:
        raise HTTPException(status_code=503, detail="Indexer not initialized")
    return _indexer.get_stats()


@app.get("/api/stats/all", response_model=AllStatsResponse)
async def all_stats():
    """Get index statistics for all models."""
    from confwave.storage.milvus import MilvusStorage
    from confwave.storage.metadata import MetadataStore

    results = []
    metadata = MetadataStore(db_path=METADATA_DB)
    metadata.connect()
    song_count = metadata.get_song_count()
    metadata.disconnect()

    for config in MODEL_CONFIGS:
        model_stats = ModelStats(
            model=config["name"],
            collection=get_collection_name(config["name"]),
            embedding_dim=config["dim"],
            songs=song_count,
            embeddings=0,
            available=False,
        )

        try:
            # Check if model weights are available
            if config["type"] == "conformer":
                weights_path = get_weights_path(config["size"])
                if not weights_path.exists():
                    results.append(model_stats)
                    continue

            model_stats.available = True

            # Check embedding count
            storage = MilvusStorage(
                host=MILVUS_HOST,
                port=MILVUS_PORT,
                collection_name=get_collection_name(config["name"]),
                embedding_dim=config["dim"],
            )
            storage.connect()
            try:
                model_stats.embeddings = storage.get_embedding_count()
            except Exception:
                pass
            finally:
                storage.disconnect()

        except Exception:
            pass

        results.append(model_stats)

    return AllStatsResponse(models=results)


@app.get("/api/models")
async def list_models():
    """List all available models and their status."""
    models = []
    for config in MODEL_CONFIGS:
        model_info = {
            "name": config["name"],
            "type": config["type"],
            "embedding_dim": config["dim"],
            "available": True,
        }

        if config["type"] == "conformer":
            weights_path = get_weights_path(config["size"])
            model_info["available"] = weights_path.exists()
            model_info["weights_path"] = str(weights_path)

        models.append(model_info)

    return {"models": models}


@app.get("/api/songs")
async def list_songs():
    """List all indexed songs."""
    if _recognizer is None:
        raise HTTPException(status_code=503, detail="Recognizer not initialized")

    songs = _recognizer._metadata.get_all_songs()
    return [
        {
            "id": song.id,
            "title": song.title,
            "artist": song.artist,
            "filename": song.filename,
            "duration": song.duration,
            "duration_formatted": song.duration_formatted,
        }
        for song in songs
    ]


@app.get("/api/songs/{song_id}/embeddings")
async def get_song_embeddings_count(song_id: int):
    """Get embedding count for a specific song."""
    if _recognizer is None:
        raise HTTPException(status_code=503, detail="Recognizer not initialized")

    song = _recognizer._metadata.get_song_by_id(song_id)
    if not song:
        raise HTTPException(status_code=404, detail="Song not found")

    count = _recognizer._milvus.get_song_embedding_count(song_id)
    return {
        "song_id": song_id,
        "title": song.title,
        "artist": song.artist,
        "embedding_count": count,
    }


def create_app() -> FastAPI:
    """Create and return the FastAPI application."""
    return app
