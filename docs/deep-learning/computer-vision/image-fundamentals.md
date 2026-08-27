---
title: "Image Fundamentals"
tags:
  - computer-vision
  - "difficulty: beginner"
last_reviewed: 2026-07
---
# Image Fundamentals

## TL;DR

Digital images are grids of pixels, each storing color information in channels (RGB, grayscale, or other color spaces). Most vision pipelines begin by converting raw pixel values into a normalized tensor, then apply convolution filters to extract features. Understanding how pixels represent scenes — and how basic operations like convolution, resizing, and color-space conversion work — is the prerequisite for everything else in computer vision.

## Intuition

An image is a 2D array of samples. Each sample (pixel) records the light intensity at that point. Color images stack three channels — red, green, blue — because the human eye has three cone types. Grayscale images use one channel. Beyond RGB, other color spaces (HSV, Lab, YCbCr) separate luminance from chrominance, which is useful for tasks like histogram equalization or compression.

Most image operations are local: you look at a small window of pixels, compute something, and write the result to a corresponding output pixel. This local-window pattern is called **filtering**, and convolution is its mathematical formulation.

!!! tip "Analogy"
    A digital image is like a spreadsheet where each cell contains a brightness number. A grayscale image is one sheet; a color image is three stacked sheets (R, G, B). Every operation is just arithmetic on cells — alone or with their neighbors. The magic is that careful arithmetic reveals edges, textures, shapes, and ultimately objects.

## How Pixels Represent Images

A digital image is defined by two attributes: **resolution** (width × height) and **bit depth** (bits per pixel). An 8-bit grayscale image stores integers 0 (black) to 255 (white). An 8-bit RGB image stores three such values per pixel, giving $256^3 \approx 16.7$ million possible colors.

$$I[x, y] = \text{intensity at row } x, \text{ col } y$$


For color images, each pixel is a vector:

$$I[x, y] = \begin{bmatrix} R[x, y] \\ G[x, y] \\ B[x, y] \end{bmatrix}$$


Read this as: at every spatial position, three numbers describe the red, green, and blue brightness. The triplet defines a color.

| Symbol | Meaning |
|---|---|
| $I[x, y]$ | pixel intensity at position $(x, y)$ |
| $R, G, B$ | red, green, blue channel values (0–255) |
| $H, W$ | image height and width in pixels |

**Mini-example:** A 3×3 grayscale image:

$$\begin{bmatrix} 0 & 50 & 200 \\ 10 & 80 & 180 \\ 20 & 100 & 250 \end{bmatrix}$$


Top-left is black (0); bottom-right is near-white (250).

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a coloring book with tiny squares. Each square (pixel) gets one color. For grayscale, you use a black crayon and press harder for darker squares — 0 is no color (white), 255 is super dark (black). For color, you have three crayons — red, green, blue — and you blend them in each square. That's all a digital image is: a giant grid of colored squares. Your phone screen has millions of them.

## Color Spaces

RGB is not the only way to represent color. Different color spaces make certain operations easier.

### RGB

The native format for displays and cameras. Red, green, and blue channels are correlated — changing brightness means changing all three. This makes RGB suboptimal for compression or histogram operations.

### HSV (Hue, Saturation, Value)

HSV decouples color (hue) from intensity (value) and purity (saturation). This is useful for color-based segmentation — you can threshold on hue without being affected by lighting changes.

Conversion from RGB to HSV:

Given $R, G, B \in [0, 1]$, let $C_{\text{max}} = \max(R, G, B)$, $C_{\text{min}} = \min(R, G, B)$, $\Delta = C_{\text{max}} - C_{\text{min}}$.

$$H = 60^\circ \times \begin{cases} 0 & \text{if } \Delta = 0 \\ \left(\frac{G - B}{\Delta} \bmod 6\right) & \text{if } C_{\text{max}} = R \\ \left(\frac{B - R}{\Delta} + 2\right) & \text{if } C_{\text{max}} = G \\ \left(\frac{R - G}{\Delta} + 4\right) & \text{if } C_{\text{max}} = B \end{cases}$$

This line isolates the intermediate quantity that the next equation solves or substitutes.



$$S = \begin{cases} 0 & \text{if } C_{\text{max}} = 0 \\ \frac{\Delta}{C_{\text{max}}} & \text{otherwise} \end{cases}$$

This line isolates the intermediate quantity that the next equation solves or substitutes.



$$V = C_{\text{max}}$$


The hue angle tells you which dominant color family the pixel belongs to. Saturation is how intense that color is (vs. gray). Value is the brightness.

| Symbol | Meaning |
|---|---|
| $H$ | hue angle (0–360°) |
| $S$ | saturation (0–1) |
| $V$ | value / brightness (0–1) |
| $\Delta$ | spread between brightest and darkest channel |

**Mini-example:** Pure red RGB = (1, 0, 0) → HSV = (0°, 1, 1). A desaturated red RGB = (1, 0.5, 0.5) → HSV = (0°, 0.5, 1) — same hue, less intense.

???+ eli5 "🧸 Explain Like I'm 5"
    RGB is like mixing three paint buckets. HSV is like describing a crayon by its color name (hue), how much gray is mixed in (saturation), and how bright the light is (value). If you want to find all the blue things in a picture, HSV makes it easy — just look for pixels where H is around 240°. In RGB, "blue" could be (0,0,255) or (50,50,255) and you'd have to write a complicated rule.

Image Search and Similarity docs cover how color histograms are used as early image descriptors.

## Basic Convolution Operation

Convolution is the foundation of image filtering and neural network processing. A kernel (small matrix) slides over the image, computing a weighted sum at each position.

For an input image $I$ and kernel $K$ of size $k_h \times k_w$:

$$(I * K)[x, y] = \sum_{i=-a}^{a} \sum_{j=-b}^{b} K[i, j] \cdot I[x + i, y + j]$$


where $a = \lfloor k_h / 2 \rfloor$, $b = \lfloor k_w / 2 \rfloor$.

Read this as: center the kernel over pixel $(x, y)$. Multiply each kernel weight by the image pixel underneath. Sum everything up. The result is the new pixel value at $(x, y)$.

| Symbol | Meaning |
|---|---|
| $I * K$ | convolution of image I with kernel K |
| $K[i, j]$ | kernel weight at offset $(i, j)$ |
| $k_h, k_w$ | kernel height and width |

**Mini-example:** A 3×3 blur kernel (box blur):

$$K = \frac{1}{9} \begin{bmatrix} 1 & 1 & 1 \\ 1 & 1 & 1 \\ 1 & 1 & 1 \end{bmatrix}$$


Applied to a 3×3 patch where center pixel = 100 and neighbors range 80–120: the result ≈ 100 (a smoothed version of the patch).

???+ eli5 "🧸 Explain Like I'm 5"
    Think of a tiny window that fits over 9 squares of your coloring book at once. Each square in the window has a "vote" — a number you multiply by the square's color. Add up all 9 votes and that's the new color for the center square. Slide the window one square to the right and repeat. The box blur kernel gives every neighbor an equal vote, so colors get averaged and the picture looks smooth. An edge-detection kernel gives opposing votes to left vs right squares — if they're different, the sum is big (an edge!). If they're the same, the votes cancel out (no edge).

## Common Image Filters

**Blur / Smoothing** — Averaging neighbors reduces noise but loses detail. Used as a preprocessing step for edge detection.

**Sharpening** — Emphasizes pixel differences with a kernel that has a large positive center and negative neighbors. Increases local contrast.

**Edge Detection (Sobel, Prewitt)** — Compute gradients in $x$ and $y$ directions. High gradient magnitude = edge.

**Gaussian Blur** — Weighted average where nearby pixels contribute more. Kernel values follow a 2D Gaussian distribution:

$$G(x, y) = \frac{1}{2\pi\sigma^2} e^{-\frac{x^2 + y^2}{2\sigma^2}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    A Gaussian blur is like smearing a wet painting gently with your thumb. For each pixel,
    you take a weighted average of its neighbors — nearby neighbors count more, far ones count
    less. The weights come from a bell-shaped hill centered at the pixel: tall in the middle,
    gradually sloping to zero at the edges. The σ (sigma) parameter sets how wide the hill is:
    small σ = tiny smear (barely blurred), large σ = wide smear (very blurry). Used before
    edge detection to smooth out noise, so the detector finds real edges instead of noise spikes.

The standard deviation $\sigma$ controls how much smoothing occurs: larger $\sigma$ blurs more.

## Image Preprocessing for Deep Learning

Raw pixel values (0–255) are rarely fed directly into neural networks. Standard preprocessing:

1. **Normalization**: Scale to [0, 1] by dividing by 255. Optionally standardize per channel using dataset mean and std.
2. **Resizing**: Most models expect fixed input sizes (224×224, 256×256, etc.). Resize with interpolation (bilinear, bicubic).
3. **Data Augmentation**: Random crops, flips, rotations, color jitter to improve generalization.

## Code Implementation

### Loading and Displaying Images

```python
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

img = Image.open("photo.jpg").convert("RGB")
print(f"Size: {img.size}")  # (width, height)

# Convert to numpy array: shape (H, W, 3), values 0-255
arr = np.array(img)
print(f"Array shape: {arr.shape}")  # (H, W, 3)

# Convert to float [0, 1] for neural network input
normalized = arr.astype(np.float32) / 255.0
```

### Applying a Convolution Filter from Scratch

```python
def convolve2d(image, kernel):
    """
    image: (H, W) grayscale array
    kernel: (k, k) kernel
    Returns: (H-k+1, W-k+1) output
    """
    k = kernel.shape[0]
    pad = k // 2
    padded = np.pad(image, pad, mode="edge")

    # Use im2col approach for efficiency
    H, W = image.shape
    out_h, out_w = H - k + 1 + 2*pad, W - k + 1 + 2*pad
    output = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            patch = padded[i:i+k, j:j+k]
            output[i, j] = np.sum(patch * kernel)
    return output

# Simple edge detection
sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]])

# Load grayscale and apply
gray = np.array(Image.open("photo.jpg").convert("L"), dtype=np.float32)
edges = convolve2d(gray, sobel_x)
```

## Interview Angle

Interviewers ask about image fundamentals to assess whether you understand the data your models consume. They want to see that you can reason about pixel-level operations and their implications.

!!! info "What Interviewers Want to Hear"
    - **Color spaces matter for the task.** RGB is fine for classification; HSV is better for color-based segmentation; YCbCr helps with compression.
    - **Convolution is the core operation.** Understand both the mechanics (kernel sliding, weighted sum) and the parameter-efficiency argument.
    - **Preprocessing is not optional.** Normalization, resizing, and augmentation are the difference between a model that converges and one that doesn't.

**Common question phrasings:**

- "What is a pixel, and how does a color image differ from a grayscale one at the data level?"
- "Walk me through how a 3×3 convolution filter works on a 5×5 image."
- "When would you use HSV instead of RGB?"
- "What preprocessing steps do you apply before feeding images to a CNN?"
- "How does the Sobel operator detect edges?"
- "What happens to image information when you resize from 1000×1000 to 224×224?"

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Forgetting that convolution in deep learning frameworks is actually cross-correlation (no kernel flip). It doesn't matter because weights are learned, but it matters for mathematical correctness.
    - **Mistake:** Normalizing per image instead of per dataset. Use dataset-wide mean and std for standardization. Per-image normalization destroys color constancy.
    - **Mistake:** Applying Gaussian blur with too-large $\sigma$ before edge detection. You'll smooth away the edges you're trying to find.
    - **Mistake:** Treating image resizing as lossless. Downsampling loses high-frequency detail (sharp edges, fine text). The interpolation method matters — nearest-neighbor creates aliasing; bilinear is safer.

## Connections

- **Prerequisite:** [Convolutional Neural Networks](../architectures/cnns.md) — Image convolution is the building block of every CNN
- **Related:** [Convolutions Deep Dive](convolutions-deep-dive.md) — Stride, padding, dilated, and depthwise variants
- **Related:** [Data Augmentation](../training-practices/data-augmentation.md) — How preprocessing and augmentation improve vision models
- **Next:** [Object Detection](object-detection.md) — Pixels → features → bounding boxes
- **System Design:** [Image Search and Similarity](../../ml-system-design/computer-vision/image-search-and-similarity.md) — Uniform color LBP histograms as handcrafted features

## References

- Gonzalez & Woods, *Digital Image Processing* (4th ed.) — The canonical text
- [A guide to convolution arithmetic for deep learning](https://arxiv.org/abs/1603.07285) — Dumoulin & Visin, 2016

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does each pixel in an 8-bit grayscale image represent?", "options": ["A color from a 256-color palette", "An integer intensity from 0 (black) to 255 (white)", "A floating-point value between 0 and 1", "Three bytes for red, green, and blue"], "correct": 1, "explanation": "An 8-bit grayscale image stores a single integer 0-255 per pixel, where 0 is black and 255 is white."}, {"question": "What is the advantage of HSV over RGB for color-based segmentation?", "options": ["HSV is faster to compute", "HSV decouples color from brightness, making hue-based thresholding robust to shadows and lighting changes", "HSV uses fewer bits per pixel", "HSV is the native format for all cameras"], "correct": 1, "explanation": "HSV separates hue (the color family) from value (brightness). This means you can threshold on hue alone to find all red objects regardless of whether they are in direct sunlight or shadow."}, {"question": "In a 2D convolution with a 3x3 kernel, how many multiplications are needed per output pixel?", "options": ["3", "9", "27", "1"], "correct": 1, "explanation": "A 3x3 kernel has 9 weights. Each output pixel is the sum of 9 element-wise multiplications between kernel weights and the corresponding image pixels."}, {"question": "What does a Sobel edge detection kernel compute?", "options": ["The average intensity of a neighborhood", "An approximation of the image gradient in a specific direction", "The median pixel value", "The color histogram of the region"], "correct": 1, "explanation": "The Sobel operator approximates the image gradient (first derivative). Large gradient magnitude indicates a rapid intensity change, which corresponds to an edge."}, {"question": "Why is per-image normalization problematic for deep learning?", "options": ["It destroys color constancy by making the same object look different in different images", "It causes numerical overflow", "It is computationally expensive", "It improves accuracy too much and causes overfitting"], "correct": 0, "explanation": "Per-image normalization shifts each image to the same mean and variance, which means an object with the same physical appearance gets different pixel values depending on the other pixels in its image. Use dataset-wide mean and std instead."}]'></div>

