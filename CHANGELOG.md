# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] — 2025-04-18

### Added
- Full ensemble pipeline with multiple engine support
- **rembg engine** (u2net) — baseline, fast, always available
- **BRIA RMBG 2.0 engine** — higher quality, requires PyTorch
- **BiRefNet engine** — best quality, optional, requires PyTorch
- 5-heuristic scoring system (foreground, background, edge, center, consensus)
- Automated winner selection with review/low-confidence flags
- CSV and JSON reporting with per-image scoring breakdown
- Contact sheet generation for flagged images
- Three CLI commands: `run`, `inspect`, `benchmark`
- YAML configuration with CLI overrides
- macOS bootstrap script (`scripts/bootstrap_macos.sh`)
- Model download script (`scripts/download_models.py`)
- Full test suite (28 tests) covering discovery, preprocessing, scoring, selection
- Comprehensive documentation: README.md, ARCHITECTURE.md, USAGE.md, CONTRIBUTING.md

### Notes
- v0.2.0 represents the first complete implementation of the ensemble pipeline as specified
- BRIA and BiRefNet engines are lazily loaded and skipped gracefully if PyTorch is not installed
- All processing is CPU-based; Apple Silicon MPS support is available for BRIA/BiRefNet
