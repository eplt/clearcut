"""Hashing utilities for clearcut."""

import hashlib
from pathlib import Path


def hash_file(path: str | Path, algorithm: str = "sha256") -> str:
    """Compute a hash of a file's contents."""
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def hash_bytes(data: bytes, algorithm: str = "sha256") -> str:
    """Compute a hash of raw bytes."""
    h = hashlib.new(algorithm)
    h.update(data)
    return h.hexdigest()


def cache_key(source_hash: str, engine_name: str, config_hash: str = "") -> str:
    """Generate a cache key from source hash, engine name, and optional config hash."""
    raw = f"{source_hash}:{engine_name}:{config_hash}"
    return hashlib.sha256(raw.encode()).hexdigest()
