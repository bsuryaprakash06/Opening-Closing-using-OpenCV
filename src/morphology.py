"""Core morphological opening, closing, and synthetic noise helpers."""

from pathlib import Path
from typing import Literal, Optional, Tuple, Union

import cv2
import numpy as np

KernelShape = Literal["rect", "ellipse", "cross"]

_SHAPE_MAP = {
    "rect": cv2.MORPH_RECT,
    "ellipse": cv2.MORPH_ELLIPSE,
    "cross": cv2.MORPH_CROSS,
}


def load_image(path: Union[str, Path], grayscale: bool = True) -> np.ndarray:
    """Load an image from disk after validating that the file exists."""
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(image_path), flag)
    if image is None:
        raise ValueError(f"Failed to decode image file: {image_path}")
    return image


def create_text_canvas(
    text: str = "SURYA",
    size: Tuple[int, int] = (600, 600),
    origin: Tuple[int, int] = (50, 300),
    font_scale: float = 5.0,
    thickness: int = 25,
) -> np.ndarray:
    """Create a black single-channel canvas with white foreground text."""
    height, width = size
    if height <= 0 or width <= 0:
        raise ValueError("Canvas dimensions must be positive integers.")

    canvas = np.zeros((height, width), dtype=np.uint8)
    cv2.putText(
        canvas,
        text=text,
        org=origin,
        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
        fontScale=font_scale,
        color=255,
        thickness=thickness,
        lineType=cv2.LINE_AA,
    )
    return canvas


def add_salt_noise(
    image: np.ndarray,
    density: float = 0.05,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Inject bright background salt impulses into an image."""
    if not 0.0 <= density <= 1.0:
        raise ValueError("Noise density must be between 0.0 and 1.0.")
    rng = np.random.default_rng(seed)
    mask = rng.random(image.shape[:2]) < density
    noisy = image.copy()
    noisy[mask] = 255
    return noisy


def add_pepper_noise(
    image: np.ndarray,
    density: float = 0.05,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Inject dark foreground pepper voids into an image."""
    if not 0.0 <= density <= 1.0:
        raise ValueError("Noise density must be between 0.0 and 1.0.")
    rng = np.random.default_rng(seed)
    mask = rng.random(image.shape[:2]) < density
    noisy = image.copy()
    noisy[mask] = 0
    return noisy


def create_kernel(size: int = 5, shape: KernelShape = "rect") -> np.ndarray:
    """Build a structuring element kernel after validating odd positive size and shape."""
    if not isinstance(size, int) or isinstance(size, bool) or size < 1 or size % 2 == 0:
        raise ValueError("Kernel size must be an odd positive integer (>= 1).")
    if shape not in _SHAPE_MAP:
        raise ValueError(f"Unsupported kernel shape '{shape}'. Choose from: {tuple(_SHAPE_MAP)}")

    if shape == "rect":
        return np.ones((size, size), dtype=np.uint8)
    return cv2.getStructuringElement(_SHAPE_MAP[shape], (size, size))


def _apply_morphology(
    image: np.ndarray,
    op: int,
    kernel_size: int,
    iterations: int,
    shape: KernelShape,
) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    if not isinstance(iterations, int) or isinstance(iterations, bool) or iterations < 1:
        raise ValueError("Iterations must be a positive integer (>= 1).")
    kernel = create_kernel(size=kernel_size, shape=shape)
    return cv2.morphologyEx(image, op, kernel, iterations=iterations)


def apply_opening(
    image: np.ndarray,
    kernel_size: int = 5,
    iterations: int = 1,
    shape: KernelShape = "rect",
) -> np.ndarray:
    """Apply morphological opening (erosion followed by dilation) to remove background noise."""
    return _apply_morphology(image, cv2.MORPH_OPEN, kernel_size, iterations, shape)


def apply_closing(
    image: np.ndarray,
    kernel_size: int = 5,
    iterations: int = 1,
    shape: KernelShape = "rect",
) -> np.ndarray:
    """Apply morphological closing (dilation followed by erosion) to fill foreground holes."""
    return _apply_morphology(image, cv2.MORPH_CLOSE, kernel_size, iterations, shape)
