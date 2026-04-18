#!/usr/bin/env python3
"""Download model weights for clearcut engines."""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def download_bria(output_dir: str = "models/bria"):
    """Download BRIA RMBG 2.0 model weights."""
    from transformers import AutoModelForImageSegmentation, AutoProcessor

    print("Downloading BRIA RMBG 2.0 model...")
    model_id = "briaai/RMBG-2.0"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageSegmentation.from_pretrained(model_id, trust_remote_code=True)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    processor.save_pretrained(str(output))
    model.save_pretrained(str(output))
    print(f"BRIA model saved to {output}")


def download_birefnet(output_dir: str = "models/birefnet"):
    """Download BiRefNet model weights."""
    from transformers import AutoModelForImageSegmentation, AutoProcessor

    print("Downloading BiRefNet model...")
    model_id = "ZhengPeng7/BiRefNet"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageSegmentation.from_pretrained(model_id, trust_remote_code=True)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    processor.save_pretrained(str(output))
    model.save_pretrained(str(output))
    print(f"BiRefNet model saved to {output}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download model weights")
    parser.add_argument("--engine", choices=["bria", "birefnet", "all"], default="all")
    parser.add_argument("--output-dir", default="models")
    args = parser.parse_args()

    if args.engine in ("bria", "all"):
        download_bria(os.path.join(args.output_dir, "bria"))
    if args.engine in ("birefnet", "all"):
        download_birefnet(os.path.join(args.output_dir, "birefnet"))
