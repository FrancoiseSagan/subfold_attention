"""Lazy loader for the compiled SubFold-FP4 SM120 CUDA extension."""

from __future__ import annotations

from build import build_extension

_EXT = None


def get_ext():
    """Return the cached CUDA extension module, building it on first use."""
    global _EXT
    if _EXT is None:
        _EXT = build_extension(verbose=False)
    return _EXT
