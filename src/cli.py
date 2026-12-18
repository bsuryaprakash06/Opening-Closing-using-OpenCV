"""Command-line runner for morphological opening and closing."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

import cv2

from src.morphology import (
    add_pepper_noise,
    add_salt_noise,
    apply_closing,
    apply_opening,
    create_text_canvas,
    load_image,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the opening/closing CLI."""
    parser = argparse.ArgumentParser(
        description="Apply morphological opening and/or closing using OpenCV."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional path to an input image. Generates a synthetic text canvas when omitted.",
    )
    parser.add_argument(
        "--op",
        choices=("open", "close", "both"),
        default="both",
        help="Morphological operation to apply (default: both).",
    )
    parser.add_argument(
        "--noise",
        choices=("none", "salt", "pepper", "auto"),
        default="auto",
        help="Optional noise simulation before filtering ('auto' injects salt for open, pepper for close).",
    )
    parser.add_argument(
        "--noise-density",
        type=float,
        default=0.05,
        help="Fraction of pixels corrupted when noise is enabled (default: 0.05).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible noise simulation (default: 42).",
    )
    parser.add_argument(
        "--kernel-size",
        type=int,
        default=5,
        help="Odd positive integer structuring element dimension (default: 5).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=1,
        help="Number of times to apply the morphological operation (default: 1).",
    )
    parser.add_argument(
        "--shape",
        choices=("rect", "ellipse", "cross"),
        default="rect",
        help="Structuring element shape (default: rect).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory where output images are written (default: output).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run morphological opening/closing from CLI arguments and save outputs."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.input is not None:
        source = load_image(args.input, grayscale=True)
        stem = args.input.stem
    else:
        source = create_text_canvas()
        stem = "synthetic_text"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output_dir / f"{stem}_original.png"), source)

    if args.op in ("open", "both"):
        open_input = (
            add_salt_noise(source, density=args.noise_density, seed=args.seed)
            if args.noise in ("salt", "auto")
            else add_pepper_noise(source, density=args.noise_density, seed=args.seed)
            if args.noise == "pepper"
            else source
        )
        opened = apply_opening(
            open_input,
            kernel_size=args.kernel_size,
            iterations=args.iterations,
            shape=args.shape,
        )
        cv2.imwrite(str(args.output_dir / f"{stem}_opened.png"), opened)

    if args.op in ("close", "both"):
        close_input = (
            add_pepper_noise(source, density=args.noise_density, seed=args.seed)
            if args.noise in ("pepper", "auto")
            else add_salt_noise(source, density=args.noise_density, seed=args.seed)
            if args.noise == "salt"
            else source
        )
        closed = apply_closing(
            close_input,
            kernel_size=args.kernel_size,
            iterations=args.iterations,
            shape=args.shape,
        )
        cv2.imwrite(str(args.output_dir / f"{stem}_closed.png"), closed)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
