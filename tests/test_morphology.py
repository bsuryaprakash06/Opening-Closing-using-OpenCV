"""Unit tests for morphological opening, closing, noise simulation, and CLI."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.cli import main as cli_main
from src.morphology import (
    add_pepper_noise,
    add_salt_noise,
    apply_closing,
    apply_opening,
    create_kernel,
    create_text_canvas,
    load_image,
)


def test_create_text_canvas_dimensions():
    canvas = create_text_canvas()
    assert canvas.shape == (600, 600)
    assert canvas.dtype == np.uint8
    assert canvas.max() == 255
    assert canvas.min() == 0
    assert int(canvas.sum()) > 0


@pytest.mark.parametrize("shape", ["rect", "ellipse", "cross"])
def test_create_kernel_shapes(shape):
    kernel = create_kernel(size=5, shape=shape)
    assert kernel.shape == (5, 5)
    assert kernel.dtype == np.uint8
    assert int(kernel.sum()) > 0


@pytest.mark.parametrize("bad_size", [0, -1, 2, 6, False])
def test_create_kernel_rejects_invalid_size(bad_size):
    with pytest.raises(ValueError, match="odd positive"):
        create_kernel(size=bad_size)


def test_opening_removes_isolated_salt_noise():
    clean = np.zeros((21, 21), dtype=np.uint8)
    clean[6:15, 6:15] = 255

    noisy = clean.copy()
    noisy[1, 1] = 255
    noisy[2, 18] = 255
    noisy[19, 3] = 255

    opened = apply_opening(noisy, kernel_size=3, iterations=1)
    assert opened[1, 1] == 0
    assert opened[2, 18] == 0
    assert opened[19, 3] == 0
    assert np.array_equal(opened[6:15, 6:15], clean[6:15, 6:15])


def test_closing_fills_isolated_pepper_holes():
    clean = np.zeros((21, 21), dtype=np.uint8)
    clean[5:16, 5:16] = 255

    noisy = clean.copy()
    noisy[10, 10] = 0
    noisy[8, 12] = 0

    closed = apply_closing(noisy, kernel_size=3, iterations=1)
    assert closed[10, 10] == 255
    assert closed[8, 12] == 255
    assert np.array_equal(closed, clean)


def test_salt_and_pepper_noise_are_deterministic_with_seed():
    canvas = create_text_canvas()
    salt_a = add_salt_noise(canvas, density=0.05, seed=7)
    salt_b = add_salt_noise(canvas, density=0.05, seed=7)
    pepper_a = add_pepper_noise(canvas, density=0.05, seed=7)
    pepper_b = add_pepper_noise(canvas, density=0.05, seed=7)

    assert np.array_equal(salt_a, salt_b)
    assert np.array_equal(pepper_a, pepper_b)
    assert int(np.count_nonzero(salt_a)) > int(np.count_nonzero(canvas))
    assert int(np.count_nonzero(pepper_a)) < int(np.count_nonzero(canvas))


def test_invalid_noise_density_raises():
    canvas = np.zeros((10, 10), dtype=np.uint8)
    with pytest.raises(ValueError, match="density"):
        add_salt_noise(canvas, density=1.5)
    with pytest.raises(ValueError, match="density"):
        add_pepper_noise(canvas, density=-0.1)


def test_load_image_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.png")


def test_cli_generates_synthetic_outputs(tmp_path: Path):
    exit_code = cli_main(["--op", "both", "--noise", "auto", "--output-dir", str(tmp_path)])
    assert exit_code == 0
    assert (tmp_path / "synthetic_text_original.png").is_file()
    assert (tmp_path / "synthetic_text_opened.png").is_file()
    assert (tmp_path / "synthetic_text_closed.png").is_file()


def test_cli_reads_custom_image(tmp_path: Path):
    input_path = tmp_path / "input.png"
    out_dir = tmp_path / "out"
    cv2.imwrite(str(input_path), create_text_canvas())

    exit_code = cli_main(
        ["--input", str(input_path), "--op", "close", "--noise", "none", "--shape", "cross", "--output-dir", str(out_dir)]
    )
    assert exit_code == 0
    assert (out_dir / "input_original.png").is_file()
    assert (out_dir / "input_closed.png").is_file()
    assert not (out_dir / "input_opened.png").exists()
