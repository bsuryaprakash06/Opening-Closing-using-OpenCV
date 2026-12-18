"""Morphological opening, closing, and noise-filtering utilities using OpenCV."""

from src.morphology import (
    add_pepper_noise,
    add_salt_noise,
    apply_closing,
    apply_opening,
    create_kernel,
    create_text_canvas,
    load_image,
)

__all__ = [
    "add_pepper_noise",
    "add_salt_noise",
    "apply_closing",
    "apply_opening",
    "create_kernel",
    "create_text_canvas",
    "load_image",
]
