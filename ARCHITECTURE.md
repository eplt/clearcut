# Architecture

Detailed design documentation for ClearCut.

---

## System Overview

ClearCut is a **layered batch-processing pipeline** for background removal. Each layer has a single responsibility, communicates with adjacent layers through well-defined data types, and handles its own errors gracefully.

```
┌──────────────────────────────────────────────────────────────────┐
│                         CLI Layer                                 │
│  (Typer commands: run, inspect, benchmark)                       │
├──────────────────────────────────────────────────────────────────┤
│                      Orchestrator Layer                           │
│  (Pipeline: coordinates discovery → engines → scoring → output)  │
├──────────┬──────────┬──────────┬──────────┬──────────┬───────────┤
│Discovery │Preprocess│  Engine  │ Scoring  │Selection │Reporting  │
│          │          │ Adapters │          │          │           │
├──────────┴──────────┴──────────┴──────────┴──────────┴───────────┤
│                      Utility Layer                               │
│  (I/O, image ops, timing, hashing)                              │
└──────────────────────────────────────────────────────────────────┘
```

---

## Data Flow

### Per Image

```
File path                          PreparedImage
    │                                  │
    ▼                                  ▼
┌─────────┐    ┌────────────┐    ┌──────────────┐
│ ImageFile│───▶│  prepare   │───▶│ PreparedImage│
│ (disco-  │    │  (preproc  │    │ (RGB image,  │
│  very)   │    │   .py)     │    │  hash, size) │
└─────────┘    └────────────┘    └──────┬───────┘
                                        │
                    ┌───────────────────┼───────────────────┐
                    ▼                   ▼                   ▼
              ┌──────────┐      ┌──────────┐      ┌──────────┐
              │ rembg    │      │  BRIA    │      │BiRefNet  │
              │ engine   │      │  engine  │      │  engine  │
              └────┬─────┘      └────┬─────┘      └────┬─────┘
                   │                 │                 │
                   ▼                 ▼                 ▼
              ┌──────────────────────────────────────────────┐
              │            EngineResult (xN)                  │
              │  (RGBA image, alpha mask, elapsed, metadata) │
              └─────────────────────┬────────────────────────┘
                                    │
                                    ▼
                    ┌───────────────────────────────┐
                    │       Scoring Layer            │
                    │  compute_scores() × N engines  │
                    │  → ScoredResult × N            │
                    └───────────────┬───────────────┘
                                    │
                                    ▼
                    ┌───────────────────────────────┐
                    │      Selection Layer           │
                    │  select_winner()               │
                    │  → SelectionResult             │
                    └───────────────┬───────────────┘
                                    │
                   ┌────────────────┼────────────────┐
                   ▼                ▼                ▼
            ┌───────────┐  ┌────────────┐  ┌─────────────┐
            │  Save PNG │  │  Generate  │  │   Flag for  │
            │  outputs  │  │  reports   │  │   review    │
            └───────────┘  └────────────┘  └─────────────┘
```

---

## Layer Specifications

### 1. Discovery Layer (`discovery.py`)

**Responsibility:** Scan file system paths to produce a deduplicated, sorted list of image files.

**Key types:**
```python
@dataclass(frozen=True)
class ImageFile:
    path: Path
    extension: str    # lowercase: ".png", ".jpg", ".jpeg"
    size_bytes: int
```

**Behavior:**
- Accepts file paths and directory paths as input
- Directories are scanned recursively (configurable)
- Only files matching configured extensions are included
- Duplicate paths (same resolved absolute path) are deduplicated
- Results sorted by path for deterministic ordering
- Zero-byte and unreadable files are discovered but flagged later during validation

### 2. Preprocessing Layer (`preprocess.py`)

**Responsibility:** Convert raw image files into a consistent format suitable for inference.

**Key types:**
```python
@dataclass
class PreparedImage:
    original_path: Path
    image: Image.Image          # Prepared RGB image for inference
    original_size: tuple[int, int]
    source_hash: str            # SHA256 of original file
    was_padded: bool
    pad_px: int
```

**Pipeline steps:**
1. **Open** — Pillow opens the file; failure → skip image
2. **EXIF transpose** — Apply orientation tag so rotated photos are correct
3. **Convert to RGB** — RGBA (composite on white), grayscale, palette, CMYK all become RGB
4. **Optional downscale** — If `max_dimension` is set, scale down preserving aspect ratio
5. **Optional padding** — Add border pixels to reduce subject clipping
6. **Hash** — SHA256 of raw file bytes for deduplication and cache keys

### 3. Engine Adapter Layer (`engines/`)

**Responsibility:** Abstract different background-removal models behind a common interface.

**Protocol:**
```python
class BackgroundRemovalEngine(Protocol):
    name: str
    def warmup(self) -> None: ...
    def is_available(self) -> bool: ...
    def remove_background(self, image: Image.Image) -> EngineResult: ...
```

**Result type:**
```python
@dataclass
class EngineResult:
    engine_name: str
    rgba_image: Image.Image     # RGBA with transparent background
    alpha_mask: Image.Image     # Grayscale (L mode) alpha channel
    elapsed_ms: float
    metadata: dict[str, Any]
```

#### Engine Implementations

| Engine | File | Dependencies | Load strategy |
|---|---|---|---|
| rembg | `rembg_engine.py` | `rembg[cpu]`, onnxruntime | Lazy-load via `rembg.new_session()` |
| BRIA | `bria_engine.py` | `torch`, `transformers`, `torchvision` | Lazy import in pipeline; skipped if unavailable |
| BiRefNet | `birefnet_engine.py` | `torch`, `transformers`, `torchvision` | Lazy import in pipeline; skipped if unavailable |

**Design decision:** BRIA and BiRefNet are imported lazily inside the pipeline's `initialize_engines()` method. This ensures the CLI works even when PyTorch is not installed — only rembg runs, and the missing engines are logged as skipped.

**Model loading:**
- rembg downloads its `.onnx` model automatically on first run to `~/.u2net/`
- BRIA and BiRefNet download weights from HuggingFace on first `warmup()` call
- Use `scripts/download_models.py` to pre-download weights

### 4. Scoring Layer (`scoring.py`)

**Responsibility:** Compute deterministic quality heuristics for each engine output, entirely from local image analysis (no cloud models, no ground truth required).

**Five heuristics:**

#### 4.1 Foreground Completeness (weight: 0.30)

Estimates whether the model accidentally removed parts of the subject.

**Method:**
- Compare this mask's area against the **median area** of all engine masks
- Score 100 if area ratio is within 80%–120% of median
- Penalize proportionally if mask is smaller (subject parts removed)
- Check for **holes** inside the main connected component using scipy distance transform
- Composite: `0.7 × area_score + 0.3 × holes_score`

#### 4.2 Background Suppression (weight: 0.20)

Estimates whether too much background remains.

**Method:**
- **Corner analysis** — check alpha coverage in the 4 corners (each corner = 1/8 of dimension)
- Penalize high corner coverage: `score = 100 - corner_coverage × 200`
- **Island analysis** — label connected components; if the main component is < 100% of total mask pixels, penalize
- Composite: `0.6 × corner_score + 0.4 × island_score`

#### 4.3 Edge Quality (weight: 0.25)

Estimates haloing, jagged boundaries, or over-feathering.

**Method:**
- Find contours; compute contour length relative to sqrt(area)
- Score inversely proportional to contour-to-area ratio
- Distance transform edge band analysis — thick semi-transparent edges are penalized
- Composite: `0.5 × ratio_score + 0.5 × smoothness_score`

#### 4.4 Center/Crop Sanity (weight: 0.10)

Estimates whether the subject was wrongly truncated.

**Method:**
- Check how much foreground mass touches the image border (border width = max(2, min(H,W)//50))
- If < 5% of foreground touches border → 100
- If 5%–20% → linear decrease from 100
- If > 20% → score drops toward 0

#### 4.5 Consensus (weight: 0.15)

Uses cross-engine agreement to spot outliers.

**Method:**
- Compute union and intersection of all engine masks
- Calculate **IoU** of this mask against the ensemble union
- Score = IoU × 100
- Single-engine fallback: returns 80 (neutral)

#### Composite Formula

```
final_score = Σ(weight_i × heuristic_i)
```

Runtime is tracked but excluded from the quality score in v1.

### 5. Selection Layer (`selection.py`)

**Responsibility:** Pick the winning engine output per image and flag uncertain cases.

**Algorithm:**
1. Sort engine results by `final_score` descending
2. Top result is the winner
3. If gap between 1st and 2nd < `review_gap_threshold` (default: 3.0) → flag `needs_review`
4. If best score < `minimum_acceptable_score` (default: 60.0) → flag `low_confidence`
5. If all engines fail for an image → `winner_engine = "none"`, `low_confidence = True`

### 6. Reporting Layer (`reporting.py`, `contact_sheet.py`)

**Responsibility:** Generate machine-readable and human-readable output artifacts.

**Artifacts:**

| File | Format | Content |
|---|---|---|
| `run_summary.csv` | CSV | One row per engine-per-image; all scores, flags, paths |
| `run_summary.json` | JSON | Nested per-image structure with winner, runners-up, scores |
| `timing_by_engine.csv` | CSV | Aggregate timing stats per engine |
| `low_confidence.csv` | CSV | Only flagged images (review + low confidence) |
| `review_*.png` | PNG | Per-image contact sheet |
| `review_batch.png` | PNG | Batch contact sheet of all flagged images |

**Contact sheet layout:**
```
┌─────────┬─────────┬─────────┬───────┬──────────┬──────────┬─────────┐
│Original │rembg RGBA│BRIA RGBA│Winner │rembg mask│ BRIA mask │SELECTED │
│         │(checker) │(checker)│       │(grayscale)│(grayscale)│         │
│  label  │  score  │  score  │       │          │          │  label  │
└─────────┴─────────┴─────────┴───────┴──────────┴──────────┴─────────┘
```

---

## Error Handling

ClearCut follows a **"never fail the batch"** philosophy:

| Failure point | Behavior |
|---|---|
| File can't be opened | Logged, skipped, not in reports |
| EXIF transpose fails | Logged as warning, continue without transpose |
| Engine crashes on one image | Exception caught, logged, that engine's result is missing for this image; other engines continue |
| Scoring fails for one result | Logged, that engine's score is excluded |
| All engines fail for one image | Image gets `winner_engine = "none"`, flagged as `low_confidence` |
| Config file missing | Defaults are used |
| Engine not installed | Skipped with warning; other engines run |

All exceptions include stack traces in debug-level logs.

---

## Configuration System

Two YAML files, merged at load time:

### `configs/default.yaml`

Runtime settings: extensions, scoring weights, engine toggles, thresholds.

### `configs/models.yaml`

Model metadata: HuggingFace repo IDs, local paths, license info. Not loaded at runtime; used by `scripts/download_models.py` and for documentation.

### CLI Overrides

Any config value can be overridden via CLI flags:
- `--engines rembg,bria` → enables only those engines
- `--no-save-masks` → don't write mask PNGs
- `--no-save-runnerups` → don't write runner-up PNGs

---

## Output Directory Layout

Deterministic, fully specified structure:

```
data/output/
├── selected/
│   ├── image001.png          ← Winner RGBA
│   ├── image001_bria.png     ← Runner-up (if --save-runnerups)
│   └── image002.png
├── per_engine/
│   ├── image001/
│   │   ├── rembg.png         ← Engine RGBA
│   │   ├── rembg_mask.png    ← Alpha mask (if --save-masks)
│   │   ├── bria.png
│   │   └── bria_mask.png
│   └── image002/
│       └── ...
├── reports/
│   ├── run_summary.csv
│   ├── run_summary.json
│   ├── timing_by_engine.csv
│   └── low_confidence.csv
├── contact_sheets/
│   ├── review_image001.png
│   └── review_batch.png
└── logs/
    └── run.log               ← Future: file logging
```

---

## Performance Characteristics

### Single-engine (rembg) on Apple Silicon M2

| Image size | Time per image | RAM usage |
|---|---|---|
| 512×512 | ~200ms | ~300MB |
| 1024×1024 | ~400ms | ~500MB |
| 2048×2048 | ~800ms | ~800MB |

### With BRIA RMBG 2.0 (CPU)

| Image size | Time per image | RAM usage |
|---|---|---|
| 1024×1024 | ~2–5s | ~1.5GB |

### Multi-engine

Total time = Σ(engine times) per image. Engines run sequentially in v1. Parallel processing is planned for a future release.

---

## Design Decisions

### Why not parallelize engines?

Large models (BRIA, BiRefNet) can saturate RAM on macOS. Sequential processing ensures stability. `max_workers` is configurable for future image-level parallelism.

### Why deterministic scoring?

No randomness ensures reproducible results. The same input always produces the same winner. This is critical for batch processing where you want consistent behavior.

### Why not use a learned scoring model?

A learned model would require ground-truth labeled data. The heuristic approach is fully local, needs no training data, and works well enough for the common case of clean icons, product photos, and portraits.

### Why YAML config instead of JSON/TOML?

YAML supports comments (important for documenting license restrictions), is human-editable, and is the standard in the ML ecosystem.

---

## Extensibility Points

| Extension | How |
|---|---|
| New engine | Create adapter in `engines/`, register in `pipeline.py` |
| New scoring heuristic | Add function to `scoring.py`, update weights in config |
| New report format | Add writer to `reporting.py`, call from `pipeline.generate_reports()` |
| New CLI command | Add `@app.command()` to `cli.py` |
| Custom config schema | Extend `Config` dataclass in `config.py` |
