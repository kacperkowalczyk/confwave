# ConfWave

Audio fingerprinting and recognition using Conformer neural networks. A fast, accurate music identification system with a web interface.

## Features

- **Multiple Embedding Models**: Choose between YAMNet and Conformer models
- **Audio Indexing**: Scans directories for MP3/FLAC files and extracts metadata
- **Vector Search**: Stores embeddings in Milvus for fast similarity search
- **Web UI**: Browser-based interface with microphone recording and model selection
- **REST API**: FastAPI backend for audio recognition
- **Song Position Detection**: Shows where in the song the match was found

## Model Comparison

Benchmarked on M4 Pro CPU

| Model | Embedding Dim | Embedding Time | Total Time | Accuracy | Best For |
|-------|---------------|----------------|------------|----------|----------|
| **conformer-large** | 128 | ~200ms | ~120ms | Excellent | Production use |
| conformer-medium | 128 | ~135ms | ~90ms | Good | Balanced speed/accuracy |
| conformer-small | 128 | ~130ms | ~75ms | Fair | Fast prototyping |
| yamnet | 1024 | ~1500ms | ~1600ms | Excellent | Fallback/comparison |

**Recommendation**: Use `conformer-large` for the best balance of speed and accuracy. It's **7-8x faster** than YAMNet with equivalent recognition quality.

### About the Conformer Models

The Conformer models are based on the paper ["Pretrained Conformers for Audio Fingerprinting and Retrieval"](https://arxiv.org/abs/2508.11609) (Altwlkany et al., 2025). Key advantages:

- **Temporal robustness**: Almost immune to time misalignments up to 150ms
- **Noise resistant**: Maintains accuracy even at 5dB SNR
- **Compact embeddings**: 128-dimensional (vs YAMNet's 1024) = faster search and embedding generation

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Audio Files   │────▶│   Preprocessor   │────▶│    Embedder     │
│   (MP3/FLAC)    │     │  16kHz/Mono/RMS  │     │ Conformer/YAMNet│
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                          │
                                                          ▼
┌─────────────────┐                              ┌─────────────────┐
│     SQLite      │◀─────── Song Metadata ───────│    Indexer      │
│   (metadata)    │                              │                 │
└─────────────────┘                              └────────┬────────┘
                                                          │
                                                          ▼
                                                 ┌─────────────────┐
                                                 │     Milvus      │
                                                 │   (vectors)     │
                                                 └────────┬────────┘
                                                          │
                        ┌─────────────────────────────────┘
                        ▼
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Microphone    │────▶│   FastAPI Server │────▶│   Recognizer    │
│   (Browser)     │     │   /api/recognize │     │   (matching)    │
└─────────────────┘     └──────────────────┘     └─────────────────┘
```

## Requirements

- Python 3.10+
- Docker (for Milvus)
- FFmpeg (for audio processing)
- Modern browser with microphone support

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/kacperkowalczyk/confwave.git
   cd confwave
   ```

2. **Start Milvus:**
   ```bash
   docker-compose up -d
   ```

3. **Install the package:**
   ```bash
   pip install -e .
   ```

4. **Download Conformer weights** (optional but recommended):
   ```bash
   # Download from the official repository
   # https://github.com/KemalAltwlkany/pretrained-conformers

   mkdir -p weights
   # Place the following files in the weights/ directory:
   # - ptc_small_1_5M_weights.pth
   # - ptc_medium_8_8M_weights.pth
   # - ptc_large_26_2M_weights.pth
   ```

## Usage

### 1. Index your music library

This can be done from the web UI or via CLI:

```bash
# Using Conformer (recommended)
confwave index /path/to/music --model conformer --model-size large

# Using YAMNet
confwave index /path/to/music --model yamnet
```

Options:
- `--model, -m`: Model type (`yamnet` or `conformer`)
- `--model-size`: Conformer size (`small`, `medium`, `large`)
- `--force, -f`: Re-index files even if already in database
- `--milvus-host`: Milvus server host (default: localhost)
- `--milvus-port`: Milvus server port (default: 19530)
- `--db-path`: SQLite database path (default: metadata.db)

### 2. Start the web server

```bash
# Start with Conformer (recommended)
MODEL_TYPE=conformer MODEL_SIZE=large confwave serve

# Or with YAMNet
MODEL_TYPE=yamnet confwave serve
```

Then open http://localhost:8000 in your browser.

Options:
- `--host`: Host to bind to (default: 0.0.0.0)
- `--port, -p`: Port number (default: 8000)
- `--reload`: Enable auto-reload for development

### 3. Recognize songs

1. Open the web UI at http://localhost:8000
2. **Select a model** from the dropdown (defaults to conformer-large if available)
3. Click the "Listen" button
4. Play music near your microphone
5. Click again to stop (or wait 10 seconds)
6. View the matched song with position and timing info

### 4. Benchmark all models

1. Switch to "Benchmark All" mode in the web UI
2. Upload or record audio
3. Compare results across all indexed models

### View statistics

```bash
confwave stats
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/api/recognize` | POST | Upload audio for recognition |
| `/api/benchmark` | POST | Benchmark all models |
| `/api/models` | GET | List available models |
| `/api/stats` | GET | Index statistics |
| `/api/stats/all` | GET | Stats for all models |
| `/api/songs` | GET | List indexed songs |
| `/api/health` | GET | Health check |

### Recognition API

```bash
# Recognize with specific model
curl -X POST http://localhost:8000/api/recognize \
  -F "audio=@recording.wav" \
  -F "model=conformer-large"

# Recognize with default model
curl -X POST http://localhost:8000/api/recognize \
  -F "audio=@recording.wav"
```

Response:
```json
{
  "success": true,
  "song": {
    "id": 1,
    "title": "Song Title",
    "artist": "Artist Name",
    "filename": "song.mp3",
    "duration": 215.4,
    "duration_formatted": "3:35"
  },
  "confidence": 1.0,
  "matched_segments": 8,
  "total_segments": 8,
  "model": "conformer-large",
  "embedding_time_ms": 198.5,
  "search_time_ms": 12.3,
  "song_position_formatted": "1:24",
  "estimated_song_position": 84.2
}
```

## How It Works

### Indexing
1. **Audio Loading**: Scans directories for MP3/FLAC files and extracts ID3 metadata (title, artist)
2. **Preprocessing**: Converts audio to 16kHz mono and applies RMS normalization
3. **Embedding Generation**: Passes audio through the selected model:
   - **Conformer**: 128-dimensional embeddings from 3-second segments
   - **YAMNet**: 1024-dimensional embeddings (~1 per second)
4. **Storage**: Embeddings stored in Milvus (separate collections per model), metadata in SQLite

### Recognition
1. **Recording**: Browser captures audio via MediaRecorder API
2. **Preprocessing**: Server converts to 16kHz mono with RMS normalization
3. **Embedding**: Selected model generates embeddings for the recorded audio
4. **Search**: Each embedding searched against Milvus index
5. **Voting**: Song with most matching segments wins
6. **Position**: Median timestamp of matches estimates position in song

## Project Structure

```
confwave/
├── pyproject.toml
├── docker-compose.yml
├── src/confwave/
│   ├── cli.py              # CLI commands
│   ├── indexer.py          # Indexing orchestration
│   ├── recognition.py      # Song recognition logic
│   ├── server.py           # FastAPI server
│   ├── audio/
│   │   ├── loader.py       # File scanning & metadata
│   │   └── preprocess.py   # Audio normalization
│   ├── embedding/
│   │   ├── base.py         # Base embedder interface
│   │   ├── yamnet.py       # YAMNet embeddings
│   │   └── conformer.py    # Conformer embeddings
│   ├── storage/
│   │   ├── milvus.py       # Vector storage
│   │   └── metadata.py     # SQLite operations
│   ├── models/
│   │   └── song.py         # Data models
│   └── static/
│       ├── index.html      # Recognition UI
│       └── indexing.html   # Indexing UI
```

## Dependencies

- **PyTorch / torchaudio**: Conformer model
- **TensorFlow / TensorFlow Hub**: YAMNet model
- **librosa**: Audio loading and processing
- **pymilvus**: Milvus vector database client
- **mutagen**: Audio metadata extraction
- **FastAPI / Uvicorn**: Web server
- **click**: CLI framework

## References

- [Pretrained Conformers for Audio Fingerprinting and Retrieval](https://arxiv.org/abs/2508.11609) - Altwlkany et al., 2025
- [Conformer: Convolution-augmented Transformer for Speech Recognition](https://arxiv.org/abs/2005.08100) - Gulati et al., 2020
- [YAMNet](https://tfhub.dev/google/yamnet/1) - Google's audio event classifier

## License

AGPL-3.0
