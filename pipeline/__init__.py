"""Core package for the dataset builder pipeline."""

from importlib import metadata

try:
    __version__ = metadata.version("dataset_builder")
except metadata.PackageNotFoundError:  # pragma: no cover - package not installed
    __version__ = "0.0.0"

__all__ = ["__version__"]

