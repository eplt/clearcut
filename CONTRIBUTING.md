# Contributing to ClearCut

Thank you for your interest in contributing! This guide covers the development workflow, coding standards, and how to add features.

---

## Development Setup

### 1. Clone and Set Up

```bash
git clone https://github.com/eplt/clearcut.git
cd clearcut
./scripts/bootstrap_macos.sh
source .venv/bin/activate

# Install dev dependencies
pip install -e ".[dev]"
```

### 2. Verify

```bash
# Run tests
PYTHONPATH=src pytest tests/ -v

# Run the CLI
PYTHONPATH=src python -m clearcut.cli --help
```

---

## Project Structure

```
clearcut/
├── src/clearcut/        # All source code
│   ├── engines/            # Engine adapters (plugins)
│   ├── utils/              # Helper modules
│   └── *.py                # Core modules
├── tests/                  # Test suite
├── configs/                # YAML configuration
├── scripts/                # Setup/download scripts
└── data/                   # Working data (not committed)
```

---

## Code Style

### General Conventions

- **Python**: 3.11+ syntax only
- **Line length**: 120 characters max
- **Indentation**: 4 spaces
- **Imports**: grouped as stdlib, third-party, local; alphabetical within groups
- **Type hints**: Required on all public functions and methods
- **Docstrings**: Required on all modules, classes, and public functions

### Naming

| Kind | Convention | Example |
|---|---|---|
| Modules | `snake_case.py` | `discovery.py` |
| Classes | `PascalCase` | `ImageFile`, `RembgEngine` |
| Functions | `snake_case` | `discover_images()` |
| Constants | `UPPER_SNAKE_CASE` | `MODEL_INPUT_SIZE` |
| Dataclasses | `PascalCase` | `EngineResult`, `ScoredResult` |
| Private methods | `_leading_underscore` | `_mask_to_numpy()` |

### Dataclasses

Use `@dataclass` for value objects and configuration holders:

```python
@dataclass
class EngineResult:
    engine_name: str
    rgba_image: Image.Image
    alpha_mask: Image.Image
    elapsed_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)
```

### Protocols

Use `typing.Protocol` for interfaces:

```python
class BackgroundRemovalEngine(Protocol):
    name: str
    def warmup(self) -> None: ...
    def is_available(self) -> bool: ...
    def remove_background(self, image: Image.Image) -> EngineResult: ...
```

### Error Handling

- Never let a single image failure abort the full batch
- Log exceptions at the appropriate level (`error` for failures, `warning` for non-critical)
- Use `logger.debug(traceback.format_exc())` for stack traces in debug mode

### Logging

Use structured logging with the standard library `logging` module:

```python
import logging
logger = logging.getLogger(__name__)

logger.info(f"Discovered {len(images)} image(s)")
logger.warning(f"BRIA engine skipped: torch not installed")
logger.error(f"Engine {engine.name} failed on {image_file.path.name}: {e}")
```

---

## Testing

### Running Tests

```bash
PYTHONPATH=src pytest tests/ -v
```

### Writing Tests

- Test files mirror source: `src/foo.py` → `tests/test_foo.py`
- Use descriptive test names: `test_<function>_<scenario>`
- Prefer small, focused tests over large integration tests
- Use `tempfile.TemporaryDirectory()` for file system tests

```python
def test_discover_images_in_folder():
    with tempfile.TemporaryDirectory() as tmpdir:
        (Path(tmpdir) / "img1.png").write_bytes(b"fake png")
        images = discover_images([tmpdir])
        assert len(images) == 1
        assert images[0].extension == ".png"
```

### What to Test

| Module | What to test |
|---|---|
| `discovery.py` | Extension filtering, recursion, deduplication |
| `preprocess.py` | Mode conversion, EXIF, downscaling, padding |
| `scoring.py` | Each heuristic on synthetic masks (pure/contaminated/extreme) |
| `selection.py` | Clear winner, close scores, no scores, single engine, custom thresholds |
| `reporting.py` | CSV/JSON output structure, empty input handling |

### Test Coverage

```bash
PYTHONPATH=src pytest tests/ --cov=clearcut --cov-report=html
open htmlcov/index.html
```

---

## Adding a New Engine

### Step 1: Create the Adapter

```python
# src/clearcut/engines/my_engine.py

import logging
from PIL import Image
from clearcut.engines.base import BackgroundRemovalEngine, EngineResult
from clearcut.utils.timing import Timer

logger = logging.getLogger(__name__)

class MyEngine(BackgroundRemovalEngine):
    """Background removal using MyEngine model."""

    name = "my_engine"

    def __init__(self, device: str = "cpu", model_path: str | None = None):
        self.device = device
        self.model_path = model_path
        self._model = None

    def warmup(self) -> None:
        try:
            # Load model
            self._model = ...
            logger.info("MyEngine warmed up successfully")
        except Exception as e:
            logger.error(f"MyEngine warmup failed: {e}")
            self._model = None

    def is_available(self) -> bool:
        try:
            import my_engine_lib  # noqa: F401
            return True
        except ImportError:
            return False

    def remove_background(self, image: Image.Image) -> EngineResult:
        if self._model is None:
            raise RuntimeError("MyEngine not initialized")

        with Timer() as timer:
            # Run inference
            rgba = ...
            mask = ...

        return EngineResult(
            engine_name=self.name,
            rgba_image=rgba,
            alpha_mask=mask,
            elapsed_ms=timer.elapsed_ms,
            metadata={"model": "my_model", "device": self.device},
        )
```

### Step 2: Register in Pipeline

In `src/clearcut/pipeline.py`, add to `initialize_engines()`:

```python
# my_engine
if engine_configs.get("my_engine", {}).enabled:
    cfg = engine_configs.get("my_engine")
    if cfg and cfg.enabled:
        try:
            from clearcut.engines.my_engine import MyEngine
            engine = MyEngine(device=cfg.device)
            if engine.is_available():
                engine.warmup()
                self.engines.append(engine)
                logger.info("MyEngine initialized")
        except ImportError:
            logger.warning("MyEngine skipped: dependency not installed")
```

### Step 3: Add Config Defaults

In `configs/default.yaml`:

```yaml
engines:
  my_engine:
    enabled: false
    device: cpu
```

In `configs/models.yaml`:

```yaml
engines:
  my_engine:
    model_id: "my-model-id"
    local_path: "models/my_engine"
    license: "MIT"
    notes: "Description of the model"
```

### Step 4: Add Tests

```python
# tests/test_my_engine.py

from clearcut.engines.my_engine import MyEngine

def test_my_engine_is_available():
    engine = MyEngine()
    assert isinstance(engine.is_available(), bool)
```

---

## Adding a New Scoring Heuristic

### Step 1: Implement the Function

In `src/clearcut/scoring.py`:

```python
def score_new_heuristic(binary_mask: np.ndarray) -> float:
    """Description of what this measures.
    
    Returns 0–100.
    """
    # Implementation
    return max(0.0, min(100.0, score))
```

### Step 2: Add to `compute_scores()`

```python
def compute_scores(..., weights: dict[str, float]) -> ScoredResult:
    # ...
    new = score_new_heuristic(binary_mask)

    final = (
        weights.get("foreground_completeness", 0.30) * fg
        + weights.get("background_suppression", 0.20) * bg
        # ...
        + weights.get("new_heuristic", 0.10) * new  # Add this
    )

    return ScoredResult(
        # ...
        new_heuristic=round(new, 2),  # Add field
        # ...
    )
```

### Step 3: Update Config

In `configs/default.yaml`:

```yaml
scoring:
  weights:
    # ...
    new_heuristic: 0.10
```

### Step 4: Update Reports

Add the new column to `reporting.py`'s CSV writer and `ScoredResult` dataclass.

---

## Git Workflow

### Branches

- `main` — stable, released code
- `feature/<name>` — new features
- `fix/<name>` — bug fixes
- `docs/<name>` — documentation only

### Commit Messages

Use conventional commits:

```
feat: add BiRefNet engine adapter
fix: handle zero-byte files in discovery
docs: update README with CLI examples
test: add scoring heuristic tests for edge cases
refactor: extract timer context manager to utils
```

### Before Pushing

```bash
# Run all tests
PYTHONPATH=src pytest tests/ -v

# Check imports
python -c "from clearcut.cli import app; print('OK')"
```

---

## Dependency Management

### Core Dependencies

Listed in `pyproject.toml` under `dependencies`. These are required for any engine to work.

### Optional Dependencies

ML dependencies (torch, transformers) are optional. The CLI must work with only rembg installed.

### Adding a Dependency

1. Add to `pyproject.toml`
2. Update `scripts/bootstrap_macos.sh`
3. Document in README under "Available Engines"

---

## Documentation

### When to Update Docs

- **README.md**: New commands, engines, config options
- **ARCHITECTURE.md**: New layers, data types, design decisions
- **USAGE.md**: New flags, examples, troubleshooting entries
- **CONTRIBUTING.md**: Changes to dev workflow, code style

### Docstring Style

Use Google-style docstrings:

```python
def discover_images(
    input_paths: list[str | Path],
    extensions: list[str] | None = None,
    recursive: bool = True,
) -> list[ImageFile]:
    """Scan folders for supported image files.

    Args:
        input_paths: List of file or directory paths to scan.
        extensions: Supported file extensions (e.g. ['.png', '.jpg', '.jpeg']).
        recursive: Whether to scan directories recursively.

    Returns:
        List of ImageFile objects, deduplicated and sorted by path.
    """
```

---

## Release Checklist

Before creating a release:

- [ ] All tests pass
- [ ] README is up to date with current features
- [ ] Version in `pyproject.toml` is bumped
- [ ] Changelog entry added
- [ ] Bootstrap script installs all new dependencies
- [ ] `data/` directory is in `.gitignore`
- [ ] Manual smoke test: run `run`, `inspect`, and `benchmark` commands
