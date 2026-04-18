# User Guide

Complete usage documentation for ClearCut.

---

## Table of Contents

1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [The `run` Command](#the-run-command)
4. [The `inspect` Command](#the-inspect-command)
5. [The `benchmark` Command](#the-benchmark-command)
6. [Configuration Reference](#configuration-reference)
7. [Understanding Output](#understanding-output)
8. [Using Multiple Engines](#using-multiple-engines)
9. [Adding BiRefNet](#adding-birefnet)
10. [Troubleshooting](#troubleshooting)

---

## Installation

### Prerequisites

- macOS 14+ (Sonoma or later)
- Python 3.11+ (check with `python3 --version`)
- 2 GB free disk space (for virtual environment and model weights)

### Step-by-Step

```bash
# 1. Clone the repository
git clone https://github.com/eplt/clearcut.git
cd clearcut

# 2. Run the bootstrap script
chmod +x scripts/bootstrap_macos.sh
./scripts/bootstrap_macos.sh

# 3. Activate the virtual environment
source .venv/bin/activate

# 4. Verify installation
PYTHONPATH=src python -m clearcut.cli --help
```

### Manual Installation (if bootstrap fails)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install pillow numpy pandas pyyaml rich typer "rembg[cpu]" scikit-image

# Optional: for BRIA and BiRefNet engines
pip install torch torchvision transformers
```

---

## Quick Start

### Process a folder with rembg (fastest path)

```bash
# Place your images in data/input/
cp ~/Photos/*.png data/input/

# Run the pipeline
source .venv/bin/activate
PYTHONPATH=src python -m clearcut.cli run \
  --input ./data/input \
  --output ./data/output \
  --engines rembg
```

Results appear in `data/output/selected/` — one transparent PNG per image.

---

## The `run` Command

Batch-process a folder of images through the ensemble pipeline.

### Basic Usage

```bash
PYTHONPATH=src python -m clearcut.cli run \
  --input ./my_photos \
  --output ./results
```

### Full Options

```bash
PYTHONPATH=src python -m clearcut.cli run \
  --input ./my_photos \
  --output ./results \
  --config ./configs/default.yaml \
  --engines rembg,bria \
  --save-masks \
  --save-runnerups \
  --contact-sheets \
  --verbose
```

### Flag Reference

| Flag | Short | Default | Description |
|---|---|---|---|
| `--input` | `-i` | *(required)* | Path to input folder or single image file |
| `--output` | `-o` | *(required)* | Path to output directory (created if missing) |
| `--config` | `-c` | `configs/default.yaml` | Path to YAML config file |
| `--engines` | `-e` | `rembg,bria` | Comma-separated list of engine names |
| `--save-masks` | | `True` | Save raw alpha mask PNGs per engine |
| `--no-save-masks` | | | Don't save mask PNGs (faster, less disk) |
| `--save-runnerups` | | `True` | Save non-winning engine outputs to `selected/` |
| `--no-save-runnerups` | | | Only save the winning image |
| `--contact-sheets` | | `True` | Generate visual review sheets for flagged images |
| `--no-contact-sheets` | | | Skip contact sheet generation |
| `--verbose` | `-v` | `False` | Enable debug-level logging |

### Examples

**Process a single image:**
```bash
PYTHONPATH=src python -m clearcut.cli run \
  --input ./data/input/portrait.jpg \
  --output ./data/output
```

**Process nested folders:**
```bash
PYTHONPATH=src python -m clearcut.cli run \
  --input ./data/input \
  --output ./data/output \
  --engines rembg
```

(The `recursive: true` config default means subfolders are scanned automatically.)

**Quick run, minimal output:**
```bash
PYTHONPATH=src python -m clearcut.cli run \
  --input ./data/input \
  --output ./data/output \
  --engines rembg \
  --no-save-masks \
  --no-save-runnerups \
  --no-contact-sheets
```

---

## The `inspect` Command

Debug a single image with all intermediates and a visual contact sheet.

### Usage

```bash
PYTHONPATH=src python -m clearcut.cli inspect \
  --input ./data/input/example.png \
  --engines rembg,bria
```

### What it does

1. Processes the single image through all specified engines
2. Saves each engine's RGBA output and alpha mask
3. Generates a contact sheet (`bg_inspect/contact_example.png`) showing:
   - Original image
   - Each engine's result on a checkerboard background
   - Each engine's raw mask
   - The selected winner
   - Numeric scores under each tile
4. Prints a summary to the terminal

### Output location

Results are written to `bg_inspect/` next to the input image:

```
example.png          ← original
bg_inspect/
├── contact_example.png   ← visual contact sheet
├── per_engine/
│   └── example/
│       ├── rembg.png
│       ├── rembg_mask.png
│       ├── bria.png
│       └── bria_mask.png
└── selected/
    └── example.png  ← winner
```

---

## The `benchmark` Command

Compare engine performance on a curated set of images.

### Usage

```bash
PYTHONPATH=src python -m clearcut.cli benchmark \
  --input ./data/input/sample_set \
  --output ./data/output/benchmark \
  --engines rembg,bria,birefnet
```

### What it does

1. Processes all images in the input folder
2. Runs each enabled engine on every image
3. Scores all outputs
4. Prints a ranking table to the terminal:

```
Engine Rankings:
  1. bria: 87.3 avg score
  2. rembg: 82.1 avg score
  3. birefnet: 91.5 avg score
```

5. Generates the same reports as `run` (CSV, JSON, timing)

### When to use

- Evaluating which engine works best for your specific image type
- Comparing quality vs. speed tradeoffs
- Before committing to a production engine choice

---

## Configuration Reference

Edit `configs/default.yaml` to change default behavior.

### Full Config with Comments

```yaml
# File extensions to process
input_extensions: [".png", ".jpg", ".jpeg"]

# Recurse into subdirectories
recursive: true

# Save raw alpha masks per engine
save_masks: true

# Save non-winning engine outputs
save_runnerups: true

# Max parallel workers (future; currently sequential)
max_workers: 2

# If the score gap between 1st and 2nd place is below this, flag for review
review_gap_threshold: 3.0

# If the best score is below this, flag as low confidence
minimum_acceptable_score: 60.0

# Image preprocessing
preprocess:
  exif_transpose: true    # Apply EXIF orientation tag
  pad_border_px: 0        # Add border padding (0 = disabled)
  max_dimension: null     # Downscale to max dimension (null = disabled)

# Scoring heuristic weights (must sum to ~1.0)
scoring:
  weights:
    foreground_completeness: 0.30
    background_suppression: 0.20
    edge_quality: 0.25
    center_crop_sanity: 0.10
    consensus_score: 0.15

# Engine configuration
engines:
  rembg:
    enabled: true
    model: u2net           # rembg model name
  bria:
    enabled: true
    device: cpu            # cpu or mps (Apple Silicon)
  birefnet:
    enabled: false         # Disabled by default (heavy)
    device: cpu
```

### Changing Scoring Weights

If you're processing product photos and edge quality matters more:

```yaml
scoring:
  weights:
    foreground_completeness: 0.20
    background_suppression: 0.15
    edge_quality: 0.40       # Increased from 0.25
    center_crop_sanity: 0.10
    consensus_score: 0.15
```

### Disabling an Engine

```yaml
engines:
  bria:
    enabled: false
```

Or use the CLI flag: `--engines rembg` (only lists enabled engines).

---

## Understanding Output

### Selected Images

`data/output/selected/` contains the **winning output** for each input image.

- Format: RGBA PNG (transparent background)
- Named after the original file stem
- If `--save-runnerups`, also includes `<name>_bria.png`, etc.

### Per-Engine Outputs

`data/output/per_engine/<image_name>/` contains every engine's raw output:

- `<engine>.png` — RGBA image with background removed
- `<engine>_mask.png` — Grayscale alpha mask (if `--save-masks`)

### CSV Report

`data/output/reports/run_summary.csv` — the most detailed report.

Each row = one engine processing one image:

```csv
source_file,source_hash,width,height,engine,elapsed_ms,
foreground_completeness,background_suppression,edge_quality,
center_crop_sanity,consensus_score,final_score,selected,
needs_review,low_confidence,output_png_path,output_mask_path

/path/to/photo.png,abc123...,1024,1024,rembg,412.3,
98.5,95.0,92.1,100.0,80.0,94.28,True,False,False,
/path/to/per_engine/photo/rembg.png,...
```

**Key columns to watch:**
- `final_score` — overall quality (0–100)
- `selected` — `True` if this engine won
- `needs_review` — scores were too close to call
- `low_confidence` — best score was below acceptable threshold

### JSON Report

`data/output/reports/run_summary.json` — easier to parse programmatically:

```json
{
  "total_images": 44,
  "images": [
    {
      "source_file": "/path/to/photo.png",
      "source_hash": "abc123...",
      "width": 1024,
      "height": 1024,
      "winner": "rembg",
      "winner_score": 94.28,
      "needs_review": false,
      "low_confidence": false,
      "engines": [
        { "name": "rembg", "final_score": 94.28, "elapsed_ms": 412.3 }
      ]
    }
  ]
}
```

### Timing Report

`data/output/reports/timing_by_engine.csv`:

```csv
engine,images_processed,mean_elapsed_ms,median_elapsed_ms,p95_elapsed_ms
rembg,44,397.1,394.8,414.8
bria,44,2847.3,2612.0,4201.5
```

### Contact Sheets

For images flagged as `needs_review` or `low_confidence`:

- `data/output/contact_sheets/review_<name>.png` — per-image sheet
- `data/output/contact_sheets/review_batch.png` — all flagged images in one sheet

Open these in any image viewer to visually compare engine outputs.

---

## Using Multiple Engines

### rembg + BRIA (recommended for quality)

```bash
# Install BRIA dependencies first
pip install torch torchvision transformers

PYTHONPATH=src python -m clearcut.cli run \
  --input ./data/input \
  --output ./data/output \
  --engines rembg,bria
```

Expected: ~3–6 seconds per image (rembg ~400ms + BRIA ~2–5s).

### What to expect

- rembg is fast and handles most clean images well
- BRIA catches edge cases: fine hair, transparent objects, complex backgrounds
- The scoring system picks the best output per image automatically
- If both engines agree closely, the image is flagged for review

---

## Adding BiRefNet

BiRefNet is the highest-quality engine but requires significant RAM and time.

### Install

```bash
pip install torch torchvision transformers
```

### Enable in config

Edit `configs/default.yaml`:

```yaml
engines:
  birefnet:
    enabled: true
    device: cpu
```

### Run

```bash
PYTHONPATH=src python -m clearcut.cli run \
  --input ./data/input \
  --output ./data/output \
  --engines rembg,bria,birefnet
```

### Performance note

BiRefNet can take 5–15 seconds per 1024×1024 image on CPU and uses ~2–3 GB RAM. Use it selectively for high-value images.

---

## Troubleshooting

### "No engines are available/enabled!"

- Check `--engines` flag lists valid engine names
- Verify rembg is installed: `pip show rembg`
- For BRIA/BiRefNet: `pip show torch transformers`

### BRIA engine skipped: torch/transformers not installed

Install the ML dependencies:
```bash
pip install torch torchvision transformers
```

### rembg download fails

The u2net model downloads automatically on first run from GitHub. If your network blocks it:

```bash
# Manual download
python -c "from rembg import new_session; new_session('u2net')"
```

### Out of memory

- Close other applications
- Reduce image sizes: set `max_dimension: 1024` in config
- Disable heavy engines: `--engines rembg`

### Slow processing

- BRIA on CPU is inherently slow (~2–5s/image)
- Use only rembg for speed: `--engines rembg` (~400ms/image)
- Large images take longer; consider `max_dimension` in config

### "Zero-byte file" warning

The file is empty. Delete it or replace it with a valid image.

### Images not found

- Check the `--input` path is correct
- Ensure files have `.png`, `.jpg`, or `.jpeg` extensions
- With `recursive: true`, subfolders are scanned automatically

### Contact sheets not generated

- Only generated for images flagged as `needs_review` or `low_confidence`
- If all images score well, no contact sheets are produced
- Check terminal output for the flagging summary
