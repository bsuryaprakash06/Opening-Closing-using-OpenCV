# Morphological Opening and Closing Using OpenCV

## Objective
The objective of this project is to implement and evaluate fundamental morphological image processing operations—specifically opening and closing—using OpenCV and NumPy in Python. Through controlled synthetic image generation and targeted noise injection (background salt noise and foreground pepper noise), the experiment illustrates the theoretical mechanisms and practical effectiveness of morphological filtering in eliminating localized noise artifacts while preserving the overall geometry of binary shapes.

## Algorithm / Approach
Morphological transformations modify binary imagery based on shape and neighborhood interactions defined by a structuring element (kernel). In this implementation, operations are performed using a $5 \times 5$ flat rectangular structuring element via OpenCV's `cv2.morphologyEx` interface:

1. **Synthetic Input Generation**:
   A $600 \times 600$ single-channel black canvas is initialized, and white foreground text ("SURYA") is rendered at coordinates $(50, 300)$ using `cv2.putText` (`cv2.FONT_HERSHEY_SIMPLEX`, font scale 5, thickness 25).

2. **Noise Simulation**:
   - **Salt (Background) Noise**: Generated as a random binary array (`np.random.randint(0, 2, (600, 600)) * 255`) and added to the source image, distributing isolated white speckles across the background and text regions.
   - **Pepper (Foreground) Noise**: Generated as negative impulses (`-255`), combined with the source image, and clamped at zero (`black_noise_img[black_noise_img == -255] = 0`), creating random dark voids and punctures inside the solid white characters.

3. **Morphological Opening**:
   - **Definition**: Erosion followed by dilation:
     $$\text{Opening}(A, B) = (A \ominus B) \oplus B$$
   - **Application**: Executed via `cv2.morphologyEx(noise_img, cv2.MORPH_OPEN, kernel)`. The initial erosion erases isolated foreground components smaller than the structuring element (suppressing background noise), while the subsequent dilation restores the boundary dimensions of the preserved text.

4. **Morphological Closing**:
   - **Definition**: Dilation followed by erosion:
     $$\text{Closing}(A, B) = (A \oplus B) \ominus B$$
   - **Application**: Executed via `cv2.morphologyEx(black_noise_img, cv2.MORPH_CLOSE, kernel)`. The initial dilation bridges small internal gaps and covers dark holes inside the foreground, while the subsequent erosion restores the outer boundaries to their original scale.

## Operation Comparison

| Operation | OpenCV Flag | Sequence | Target Noise |
| :--- | :--- | :--- | :--- |
| **Opening** | `cv2.MORPH_OPEN` | Erosion followed by Dilation | Background salt noise (isolated bright speckles) |
| **Closing** | `cv2.MORPH_CLOSE` | Dilation followed by Erosion | Foreground pepper noise (internal dark holes) |

## Project Structure

```text
Opening-Closing-using-OpenCV/
├── src/
│   ├── __init__.py
│   ├── morphology.py                     # Opening, closing, noise simulation, and kernels
│   └── cli.py                            # Command-line runner for morphological filtering
├── tests/
│   ├── __init__.py
│   └── test_morphology.py                # Unit tests for opening, closing, and CLI
├── Opening-Closing-using-OpenCV.ipynb    # Original exploratory notebook
├── pytest.ini
├── requirements.txt
├── LICENSE
└── README.md
```

## Setup and Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Run morphological opening and closing with automatic salt/pepper noise simulation on the synthetic text canvas:

```bash
python -m src.cli --op both --noise auto --seed 42 --kernel-size 5 --output-dir output
```

Run closing on a custom image without synthetic noise injection:

```bash
python -m src.cli --input path/to/image.png --op close --noise none --shape cross --output-dir output
```

## Running Tests

```bash
python -m pytest -v
```

## Results
The experiment outputs are rendered inline within `Opening-Closing-using-OpenCV.ipynb` using Matplotlib grayscale figures:

- **Baseline Image**: Displays solid, cleanly defined white lettering on a uniform black background.
- **Opening Test**:
  - *Corrupted Input*: Displays the text heavily obscured by random background salt noise.
  - *Processed Output*: Isolated white noise points across the dark background are completely removed, leaving clean character contours with minimal degradation.
- **Closing Test**:
  - *Corrupted Input*: Displays the text degraded with dense black holes and perforations throughout the glyph strokes.
  - *Processed Output*: Internal voids within the text strokes are successfully filled, recovering solid and continuous character bodies.

## References
- OpenCV Documentation: [Morphological Transformations](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html)
- Gonzalez, R. C., & Woods, R. E., *Digital Image Processing*, 4th Edition, Pearson.
- Haralick, R. M., Sternberg, S. R., & Zhuang, X. (1987). "Image Analysis Using Mathematical Morphology." *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-9(4), 532-550.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
