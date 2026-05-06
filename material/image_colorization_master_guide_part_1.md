# Image Colorization Master Guide

## Part 1: Foundations To Your First CNN Colorization Model

This guide is written for beginner to intermediate learners who want to understand image colorization deeply enough to build real projects, debug real problems, and explain the work confidently.

Part 1 focuses on the foundation and the first complete model:

- How images are stored and processed
- Why grayscale-to-color is a difficult AI problem
- Why LAB color space is commonly used
- How to prepare image datasets
- How to build a baseline CNN colorization model
- How to train, evaluate, save, load, and debug it

Part 2 will continue with U-Net improvements, GANs, pretrained models, real-time colorization, deployment, and the final capstone project.

---

# 1. What Is Image Colorization?

Image colorization means converting a grayscale image into a color image.

At first, this sounds simple:

> Take a black-and-white image and add colors.

But technically it is a hard problem because grayscale images do not contain enough information to know the correct color.

For example, imagine a grayscale photo of a shirt. The shirt may look medium gray. In reality, it could be:

- Red
- Blue
- Green
- Brown
- Purple
- Black under strong light
- White under shadow

The grayscale image gives us brightness, but not true color.

That means image colorization is not just a conversion problem. It is a prediction problem.

The model learns patterns such as:

- Sky is often blue
- Grass is often green
- Human skin has certain color ranges
- Roads are usually gray or brown
- Bananas are often yellow
- Old photos may have low contrast and noise

But there may be many valid answers. This is why colorization is called an ambiguous problem.

## Simple Mental Model

Think of image colorization like this:

```text
Input:
  Grayscale image
  "Here is the structure, light, shadows, and objects."

Model task:
  "Guess realistic colors based on visual patterns learned from many images."

Output:
  Color image
  "Here is one possible realistic color version."
```

## Why This Project Is Useful For Learning

Image colorization is a beautiful data science and deep learning project because it teaches:

- Image representation
- Color spaces
- OpenCV image processing
- CNNs
- Dataset pipelines
- Loss functions
- Model training
- Evaluation
- Debugging
- Inference and deployment thinking

It is also visually satisfying. Learners can immediately see whether the model is doing something meaningful.

---

# 2. Understanding Digital Images And Pixels

A digital image is a grid of pixels.

Each pixel stores numeric values. These values represent brightness or color.

## Grayscale Image

A grayscale image has one channel.

Each pixel usually has a value from `0` to `255`.

```text
0   = black
255 = white
128 = medium gray
```

Example shape:

```text
height x width
256 x 256
```

In Python, a grayscale image may look like:

```python
image.shape
# (256, 256)
```

## RGB Image

An RGB image has three channels:

- R = Red
- G = Green
- B = Blue

Each pixel has three values.

Example:

```text
Pixel = [R, G, B]
Pixel = [255, 0, 0]    -> red
Pixel = [0, 255, 0]    -> green
Pixel = [0, 0, 255]    -> blue
Pixel = [255, 255, 255] -> white
Pixel = [0, 0, 0]       -> black
```

Example shape:

```python
image.shape
# (256, 256, 3)
```

This means:

```text
height = 256
width  = 256
channels = 3
```

## Image Tensors In Deep Learning

Different libraries use different image formats.

Common formats:

```text
OpenCV / NumPy image:
  H x W x C

PyTorch tensor:
  C x H x W

Batch of PyTorch images:
  N x C x H x W
```

Where:

```text
N = number of images in a batch
C = channels
H = height
W = width
```

This is one of the most common sources of errors in image projects.

## Practical Code: Load And Inspect An Image

```python
import cv2
import matplotlib.pyplot as plt

image_path = "sample.jpg"

# OpenCV loads images in BGR format, not RGB.
bgr_image = cv2.imread(image_path)

print(type(bgr_image))
print(bgr_image.shape)
print(bgr_image.dtype)
print(bgr_image.min(), bgr_image.max())

# Convert BGR to RGB for correct display with Matplotlib.
rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

plt.imshow(rgb_image)
plt.axis("off")
plt.show()
```

## Code Explanation

```python
cv2.imread(image_path)
```

Reads the image from disk as a NumPy array.

```python
bgr_image.shape
```

Shows image height, width, and channels.

```python
bgr_image.dtype
```

Usually returns `uint8`, meaning pixel values are integers from `0` to `255`.

```python
cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
```

Converts OpenCV's BGR channel order into RGB.

## Common Error: Image Looks Blue Or Weird

Problem:

```python
plt.imshow(bgr_image)
```

OpenCV loads images as BGR, but Matplotlib expects RGB.

Solution:

```python
rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
plt.imshow(rgb_image)
```

## Common Error: `NoneType` Has No Attribute `shape`

Problem:

```python
bgr_image = cv2.imread("wrong_path.jpg")
print(bgr_image.shape)
```

If the path is wrong, OpenCV returns `None`.

Solution:

```python
bgr_image = cv2.imread(image_path)

if bgr_image is None:
    raise FileNotFoundError(f"Could not load image: {image_path}")
```

## Debug Like A Pro: Image Loading Checklist

When image loading fails, check:

- Is the file path correct?
- Is the file extension correct?
- Is the image corrupted?
- Are you running the notebook/script from a different folder?
- Did OpenCV load in BGR while you expected RGB?
- Is the image grayscale but your code expects 3 channels?

---

# 3. Grayscale Vs RGB Images

A grayscale image stores intensity only.

An RGB image stores color using red, green, and blue intensities.

## Convert RGB To Grayscale

```python
import cv2
import matplotlib.pyplot as plt

bgr = cv2.imread("sample.jpg")
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

print(rgb.shape)
print(gray.shape)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(rgb)
plt.title("RGB")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale")
plt.axis("off")

plt.show()
```

## Why Grayscale Conversion Loses Information

When converting RGB to grayscale, three color channels become one brightness channel.

A common approximation is:

```text
gray = 0.299R + 0.587G + 0.114B
```

This means green contributes more to perceived brightness than blue.

But once this conversion happens, color information is gone.

Example:

```text
Red pixel:   [255, 0, 0]
Green pixel: [0, 130, 0]
Blue pixel:  [0, 0, 255]
```

These may become similar grayscale values depending on brightness. The model cannot perfectly reverse this.

That is why colorization is not truly "restoring" color. It is predicting plausible color.

## Mini Exercise

Try this:

1. Load any color image.
2. Convert it to grayscale.
3. Display both images.
4. Print their shapes.
5. Explain what information disappeared.

Expected learning:

- RGB has 3 channels.
- Grayscale has 1 channel.
- Color cannot be recovered exactly from grayscale.

---

# 4. Introduction To Color Channels

A color channel is one layer of an image.

For RGB:

```text
R channel: red intensity
G channel: green intensity
B channel: blue intensity
```

## Split RGB Channels

```python
import cv2
import matplotlib.pyplot as plt

bgr = cv2.imread("sample.jpg")
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

r, g, b = cv2.split(rgb)

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(r, cmap="gray")
plt.title("Red Channel")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(g, cmap="gray")
plt.title("Green Channel")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(b, cmap="gray")
plt.title("Blue Channel")
plt.axis("off")

plt.show()
```

Each channel is displayed as grayscale because each one is a 2D matrix of intensity values.

## Merge Channels Back

```python
merged_rgb = cv2.merge([r, g, b])

plt.imshow(merged_rgb)
plt.axis("off")
plt.show()
```

## Common Error: Wrong Split Order

If you split an OpenCV-loaded image before converting it to RGB:

```python
b, g, r = cv2.split(bgr)
```

The order is BGR, not RGB.

Safe habit:

```python
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
r, g, b = cv2.split(rgb)
```

---

# 5. What Are Color Spaces?

A color space is a way to represent color numerically.

RGB is one color space, but it is not the only one.

Common color spaces:

- RGB
- BGR
- HSV
- YUV
- LAB

Each color space organizes color differently.

## RGB Color Space

RGB represents color with red, green, and blue.

It is intuitive for display screens but not always ideal for deep learning colorization.

Why?

Because RGB mixes brightness and color together.

If you change the R, G, and B values, you affect both:

- How bright the pixel is
- What color the pixel is

For colorization, it is helpful to separate brightness from color.

## LAB Color Space

LAB separates lightness from color.

LAB has three channels:

```text
L = lightness
a = green-red color axis
b = blue-yellow color axis
```

In simple terms:

```text
L channel:
  structure, brightness, shadows

a and b channels:
  color information
```

This is perfect for colorization.

We can give the model the `L` channel and ask it to predict the `a` and `b` channels.

```text
Input  = L channel
Target = a and b channels
Output = predicted a and b channels
```

Then we combine:

```text
L + predicted a + predicted b = LAB image
LAB image -> RGB image
```

## Why LAB Is Used In Colorization

LAB is useful because:

- It separates brightness from color.
- Grayscale image maps naturally to the `L` channel.
- The model only needs to predict color channels.
- The input structure is preserved.
- Training is easier than predicting full RGB from scratch.

## Practical Code: RGB To LAB And Back

```python
import cv2
import matplotlib.pyplot as plt

bgr = cv2.imread("sample.jpg")
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
l_channel, a_channel, b_channel = cv2.split(lab)

reconstructed_lab = cv2.merge([l_channel, a_channel, b_channel])
reconstructed_rgb = cv2.cvtColor(reconstructed_lab, cv2.COLOR_LAB2RGB)

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(l_channel, cmap="gray")
plt.title("L Channel")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(a_channel, cmap="gray")
plt.title("a Channel")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(b_channel, cmap="gray")
plt.title("b Channel")
plt.axis("off")

plt.show()

plt.imshow(reconstructed_rgb)
plt.title("Reconstructed RGB")
plt.axis("off")
plt.show()
```

## Important LAB Range Note

OpenCV stores LAB differently depending on image type.

For `uint8` images:

```text
L range: 0 to 255
a range: 0 to 255
b range: 0 to 255
```

For many deep learning workflows, we normalize values.

Common setup:

```text
L normalized to 0 to 1
a and b shifted/scaled to approximately -1 to 1
```

One simple method:

```python
l = lab[:, :, 0] / 255.0
ab = lab[:, :, 1:] / 128.0 - 1.0
```

Later, for reconstruction:

```python
l = l * 255.0
ab = (ab + 1.0) * 128.0
```

This is simple for teaching, but you must be consistent.

## Common Error: Green Or Purple Output

Possible causes:

- You normalized `a/b` one way but denormalized another way.
- You used BGR instead of RGB before LAB conversion.
- You combined channels in the wrong order.
- Your model output range does not match your reconstruction logic.

Debug checklist:

```python
print(l.min(), l.max())
print(ab.min(), ab.max())
print(pred_ab.min(), pred_ab.max())
print(output_lab.shape)
print(output_lab.dtype)
```

## Master Tip

Always test your preprocessing and reconstruction without a model first.

Do this:

```text
RGB image -> LAB -> split L and ab -> merge same L and same ab -> RGB image
```

If the reconstructed image is wrong before training, your pipeline is broken.

Do not train a model until this test works.

---

# 6. Introduction To OpenCV For Image Processing

OpenCV is a powerful computer vision library.

In colorization projects, we use OpenCV for:

- Loading images
- Resizing images
- Converting color spaces
- Denoising
- Blurring
- Saving images
- Webcam or real-time processing

## Install Libraries

```bash
pip install opencv-python matplotlib numpy pillow torch torchvision
```

If you are using notebooks:

```bash
pip install jupyter
```

## Basic OpenCV Operations

```python
import cv2

image = cv2.imread("sample.jpg")

if image is None:
    raise FileNotFoundError("Image not found.")

resized = cv2.resize(image, (256, 256))
blurred = cv2.GaussianBlur(resized, (5, 5), 0)
gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

cv2.imwrite("resized.jpg", resized)
cv2.imwrite("gray.jpg", gray)
```

## Resize Carefully

Deep learning models need consistent input sizes.

For a first project, use:

```text
256 x 256
```

Why?

- Small enough to train faster
- Large enough to preserve basic objects
- Common size for image-to-image models

But resizing can distort images if aspect ratio changes.

Simple beginner approach:

```python
resized = cv2.resize(image, (256, 256))
```

Better approach:

- Resize shortest side
- Center crop
- Or use random crop for training

We will start simple, then improve later.

---

# 7. Image Preprocessing Techniques

Preprocessing prepares images for model training.

Bad preprocessing can destroy model performance even if the model architecture is good.

## Core Preprocessing Steps

For colorization, the basic pipeline is:

```text
1. Load RGB image
2. Resize image
3. Convert RGB to LAB
4. Split L and ab channels
5. Normalize L and ab
6. Convert to tensors
7. Feed L to model
8. Train model to predict ab
```

## Example Preprocessing Function

```python
import cv2
import numpy as np

def preprocess_image(image_path, size=(256, 256)):
    bgr = cv2.imread(image_path)

    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, size)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("float32")

    l = lab[:, :, 0] / 255.0
    ab = lab[:, :, 1:] / 128.0 - 1.0

    l = np.expand_dims(l, axis=0)
    ab = np.transpose(ab, (2, 0, 1))

    return l, ab
```

## Code Explanation

```python
lab.astype("float32")
```

Converts image values to floating point numbers. Neural networks usually work with floats.

```python
l = lab[:, :, 0] / 255.0
```

Extracts the lightness channel and scales it to `0` to `1`.

```python
ab = lab[:, :, 1:] / 128.0 - 1.0
```

Extracts the color channels and scales them roughly to `-1` to `1`.

```python
l = np.expand_dims(l, axis=0)
```

Changes shape from:

```text
H x W
```

to:

```text
1 x H x W
```

This adds the channel dimension required by PyTorch.

```python
ab = np.transpose(ab, (2, 0, 1))
```

Changes shape from:

```text
H x W x 2
```

to:

```text
2 x H x W
```

## Common Preprocessing Mistakes

### Mistake 1: Forgetting To Normalize

If input values are `0` to `255`, training can become unstable.

Better:

```python
l = l / 255.0
```

### Mistake 2: Wrong Tensor Shape

PyTorch expects:

```text
N x C x H x W
```

But OpenCV gives:

```text
H x W x C
```

Solution:

```python
tensor = np.transpose(image, (2, 0, 1))
```

### Mistake 3: Mixing RGB And BGR

Always know your format:

```text
OpenCV read: BGR
Matplotlib display: RGB
Most deep learning examples: RGB
```

### Mistake 4: Bad Resizing

If you resize all images to square shape, objects may stretch.

This is acceptable for a first baseline, but for better quality use cropping or padding.

---

# 8. Noise Reduction And Smoothing

Noise means random unwanted variation in an image.

Examples:

- Grain in old photos
- Sensor noise
- Compression artifacts
- Small color or brightness fluctuations

For image colorization, noisy grayscale images can confuse the model.

## Gaussian Blur

```python
blurred = cv2.GaussianBlur(image, (5, 5), 0)
```

Gaussian blur smooths an image by averaging nearby pixels with more weight near the center.

Use it carefully. Too much blur removes details.

## Median Blur

```python
denoised = cv2.medianBlur(image, 5)
```

Median blur is useful for salt-and-pepper noise.

## Denoising

```python
denoised = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
```

This can reduce noise while preserving edges better than simple blur.

## Should We Always Denoise?

No.

For training, avoid heavy denoising unless your target use case is noisy old photos.

Reason:

- Denoising may remove useful texture.
- Training and inference distributions should match.
- If model trains on clean images but receives noisy images, quality drops.

Better strategy:

- Train on clean images first.
- Add realistic noise augmentation later if needed.
- Use denoising as optional preprocessing for old photos.

---

# 9. Image Normalization

Normalization means scaling pixel values into a range that helps the model train.

Common ranges:

```text
0 to 255   -> raw image values
0 to 1     -> simple normalized values
-1 to 1    -> common for tanh model outputs
```

## Why Normalize?

Neural networks train better when values are small and consistent.

Raw pixel values can make gradients unstable.

## Normalization For Our Colorization Project

We will use:

```text
L input:
  0 to 1

ab target:
  approximately -1 to 1
```

Why?

- `L` is brightness and naturally fits `0` to `1`
- `ab` can be predicted with a final `tanh` layer
- `tanh` outputs values in `-1` to `1`

## Reconstruction Function

```python
import numpy as np
import cv2

def lab_to_rgb(l, ab):
    """
    l shape: 1 x H x W, values 0 to 1
    ab shape: 2 x H x W, values approximately -1 to 1
    """
    l = l.squeeze(0) * 255.0
    ab = (ab + 1.0) * 128.0
    ab = np.transpose(ab, (1, 2, 0))

    lab = np.concatenate([l[:, :, None], ab], axis=2)
    lab = np.clip(lab, 0, 255).astype("uint8")

    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return rgb
```

## Debug This Function Before Training

Use original `L` and original `ab` from one image:

```python
l, ab = preprocess_image("sample.jpg")
rgb = lab_to_rgb(l, ab)

plt.imshow(rgb)
plt.axis("off")
plt.show()
```

If this does not look like the original image, fix preprocessing first.

---

# 10. Introduction To AI In Image Processing

Traditional image processing uses hand-designed rules.

Example:

```text
If pixel value is above threshold, mark it white.
If below threshold, mark it black.
```

Deep learning uses data.

Instead of writing rules manually, we train a model to learn patterns.

For colorization:

```text
Traditional approach:
  Hand-design rules for sky, grass, skin, objects

Deep learning approach:
  Show many color images
  Convert them to grayscale/L channel
  Train model to predict missing color channels
```

## Why Deep Learning Works Well For Colorization

Colorization requires context.

For example, a gray region could be:

- Sky
- Wall
- Shirt
- Road
- Water

The model needs to understand surrounding patterns.

CNNs are good at learning visual patterns such as:

- Edges
- Corners
- Textures
- Object parts
- Larger visual structures

---

# 11. Basics Of Neural Networks

A neural network is a function with learnable parameters.

Simple view:

```text
input -> model -> prediction
```

Training means adjusting the model so prediction becomes closer to the target.

For colorization:

```text
input      = L channel
prediction = predicted ab channels
target     = real ab channels
```

The model learns by comparing:

```text
predicted ab vs real ab
```

This comparison is called loss.

## Training Loop Concept

```text
1. Load batch of images
2. Extract L and ab
3. Send L into model
4. Model predicts ab
5. Calculate loss between predicted ab and real ab
6. Backpropagate loss
7. Optimizer updates model weights
8. Repeat many times
```

## Important Terms

```text
Epoch:
  One full pass through the training dataset.

Batch:
  A small group of images processed at once.

Loss:
  Number that tells how wrong the model is.

Optimizer:
  Algorithm that updates model weights.

Learning rate:
  Controls how big each update step is.
```

---

# 12. Understanding Convolutional Neural Networks

A Convolutional Neural Network, or CNN, is a neural network designed for images.

CNNs use filters to scan an image and detect patterns.

Early layers may detect:

- Edges
- Lines
- Simple textures

Middle layers may detect:

- Shapes
- Repeated patterns
- Object parts

Deep layers may detect:

- Faces
- Trees
- Cars
- Sky regions

## Why CNNs Are Used For Colorization

Colorization needs spatial understanding.

The color of one pixel depends on nearby pixels and the object context.

CNNs preserve spatial structure better than normal fully connected networks.

## Encoder-Decoder Idea

Many colorization models use an encoder-decoder structure.

```text
Encoder:
  Compresses image into feature representation.

Decoder:
  Expands features back into image-sized output.
```

For colorization:

```text
Input:
  1 x 256 x 256 L channel

Output:
  2 x 256 x 256 ab channels
```

---

# 13. Problem Statement: Grayscale To Color

Our first model will solve this problem:

```text
Given:
  L channel of an image

Predict:
  a and b channels

Then:
  Combine L + predicted ab
  Convert LAB to RGB
```

## Why Not Predict RGB Directly?

You can predict RGB directly, but LAB is easier for a beginner colorization model.

Reason:

- Grayscale already provides brightness.
- LAB lets the model focus on missing color only.
- The original structure remains stable.

## Model Input And Output

```text
Input tensor:
  shape = N x 1 x 256 x 256

Target tensor:
  shape = N x 2 x 256 x 256

Model output:
  shape = N x 2 x 256 x 256
```

If your output shape does not match target shape, loss calculation fails.

---

# 14. Preparing Dataset For Training

To train a colorization model, we need color images.

We do not need separate grayscale images. We create grayscale/L input from color images.

## Dataset Folder Structure

Use a simple structure:

```text
dataset/
  train/
    image_001.jpg
    image_002.jpg
    image_003.jpg
  val/
    image_101.jpg
    image_102.jpg
  test/
    image_201.jpg
    image_202.jpg
```

## Dataset Choice

For beginner training:

- Use a small dataset first: 500 to 2,000 images
- Use consistent image categories if possible
- Start with natural images: landscapes, objects, people, streets

Good learning datasets:

- CIFAR-10 for small experiments
- COCO subset for diverse images
- Places365 subset for scenes
- Your own folder of images

For a first custom project, a folder of `.jpg` images is enough.

## Dataset Class In PyTorch

```python
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class ColorizationDataset(Dataset):
    def __init__(self, image_dir, size=(256, 256)):
        self.image_paths = sorted(list(Path(image_dir).glob("*.*")))
        self.size = size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = str(self.image_paths[index])

        bgr = cv2.imread(image_path)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, self.size)

        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("float32")

        l = lab[:, :, 0] / 255.0
        ab = lab[:, :, 1:] / 128.0 - 1.0

        l = torch.from_numpy(l).unsqueeze(0).float()
        ab = torch.from_numpy(ab).permute(2, 0, 1).float()

        return l, ab
```

## Code Explanation

```python
self.image_paths = sorted(list(Path(image_dir).glob("*.*")))
```

Collects all files in the image folder.

```python
__len__
```

Returns the number of images.

```python
__getitem__
```

Loads and preprocesses one image.

```python
torch.from_numpy(l).unsqueeze(0)
```

Converts the `L` channel to a tensor and adds a channel dimension.

```python
torch.from_numpy(ab).permute(2, 0, 1)
```

Converts `ab` from `H x W x 2` to `2 x H x W`.

## Test The Dataset

```python
from torch.utils.data import DataLoader

train_dataset = ColorizationDataset("dataset/train")
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)

l_batch, ab_batch = next(iter(train_loader))

print(l_batch.shape)
print(ab_batch.shape)
print(l_batch.min(), l_batch.max())
print(ab_batch.min(), ab_batch.max())
```

Expected output:

```text
torch.Size([8, 1, 256, 256])
torch.Size([8, 2, 256, 256])
L values around 0 to 1
ab values around -1 to 1
```

## Common Dataset Errors And Solutions

### Error: Empty Dataset

Symptom:

```text
num_samples should be a positive integer value
```

Cause:

- Folder path is wrong
- No image files found

Solution:

```python
print(len(train_dataset))
print(train_dataset.image_paths[:5])
```

### Error: Some Images Fail To Load

Cause:

- Corrupted files
- Non-image files in folder
- Unsupported format

Solution:

Use only valid extensions:

```python
self.image_paths = []
for ext in ["*.jpg", "*.jpeg", "*.png"]:
    self.image_paths.extend(Path(image_dir).glob(ext))
self.image_paths = sorted(self.image_paths)
```

### Error: DataLoader Crashes In Middle Of Training

Cause:

- One bad image appears later in dataset

Solution:

Run a dataset scan before training:

```python
def scan_images(image_dir):
    paths = sorted(Path(image_dir).glob("*.*"))
    bad_files = []

    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            bad_files.append(path)

    print(f"Checked: {len(paths)}")
    print(f"Bad files: {len(bad_files)}")
    return bad_files
```

---

# 15. Building A CNN Colorization Model

Now we build a simple baseline model.

This model is not the most powerful possible model. It is a learning baseline.

The goal is to understand the full workflow before improving architecture.

## Baseline CNN Architecture

```text
Input:
  1 channel L image

Encoder:
  Convolution layers learn visual features

Decoder:
  Upsampling layers reconstruct ab color channels

Output:
  2 channels: predicted a and b
```

## PyTorch Model Code

```python
import torch
import torch.nn as nn


class SimpleColorizationCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 2, kernel_size=3, stride=1, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        features = self.encoder(x)
        ab = self.decoder(features)
        return ab
```

## Code Explanation

```python
nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1)
```

Takes one input channel and produces 64 feature maps.

```python
stride=2
```

Reduces image size by half. This helps the model learn higher-level features.

```python
nn.ConvTranspose2d(...)
```

Upsamples feature maps back toward the original image size.

```python
nn.Tanh()
```

Forces output into the range `-1` to `1`, matching our `ab` normalization.

## Test Model Shape

Before training, always test shape.

```python
model = SimpleColorizationCNN()

dummy_l = torch.randn(4, 1, 256, 256)
dummy_ab = model(dummy_l)

print(dummy_ab.shape)
```

Expected:

```text
torch.Size([4, 2, 256, 256])
```

If this shape is wrong, fix the model before training.

## Common Model Shape Error

Problem:

```text
The size of tensor a must match the size of tensor b
```

Cause:

Model output shape does not match target shape.

Debug:

```python
print(pred_ab.shape)
print(real_ab.shape)
```

Fix:

- Check downsampling and upsampling layers.
- Make sure input size is divisible by your total downsampling factor.
- Use padding carefully.

---

# 16. Training The Model

Training teaches the model to predict `ab` channels from the `L` channel.

## Setup

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

train_dataset = ColorizationDataset("dataset/train", size=(256, 256))
val_dataset = ColorizationDataset("dataset/val", size=(256, 256))

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2)

model = SimpleColorizationCNN().to(device)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
```

## Why MSE Loss?

MSE means Mean Squared Error.

It measures the average squared difference between predicted and true values.

```text
MSE = average((prediction - target)^2)
```

For our baseline:

```text
prediction = predicted ab
target = real ab
```

MSE is simple and stable for beginners.

But it often creates dull or average colors because it encourages safe predictions.

We will improve this in Part 2.

## Training Function

```python
def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for l, ab in train_loader:
        l = l.to(device)
        ab = ab.to(device)

        pred_ab = model(l)
        loss = criterion(pred_ab, ab)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(train_loader)
```

## Validation Function

```python
def validate(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0

    with torch.no_grad():
        for l, ab in val_loader:
            l = l.to(device)
            ab = ab.to(device)

            pred_ab = model(l)
            loss = criterion(pred_ab, ab)

            running_loss += loss.item()

    return running_loss / len(val_loader)
```

## Full Training Loop

```python
num_epochs = 20

for epoch in range(num_epochs):
    train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
    val_loss = validate(model, val_loader, criterion, device)

    print(
        f"Epoch [{epoch + 1}/{num_epochs}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f}"
    )
```

## Save The Model

```python
torch.save(model.state_dict(), "colorization_cnn.pth")
```

## Load The Model

```python
model = SimpleColorizationCNN().to(device)
model.load_state_dict(torch.load("colorization_cnn.pth", map_location=device))
model.eval()
```

## Common Training Errors

### Error: CUDA Out Of Memory

Cause:

- Batch size too large
- Image size too large
- Model too large

Fix:

```python
batch_size = 4
```

or:

```python
size = (128, 128)
```

Also restart the runtime if memory remains stuck.

### Error: Loss Is `nan`

Possible causes:

- Learning rate too high
- Bad input values
- Corrupted data
- Division by zero somewhere

Fix:

```python
optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
```

Debug:

```python
print(torch.isnan(l).any())
print(torch.isnan(ab).any())
print(l.min(), l.max())
print(ab.min(), ab.max())
```

### Error: Model Output Is Always Gray

Possible causes:

- Model predicts near-zero `ab`
- Training too short
- Dataset too small
- MSE encourages average colors
- Reconstruction code is wrong

Debug:

```python
print(pred_ab.min().item(), pred_ab.max().item())
print(pred_ab.mean().item())
```

If `pred_ab` is almost zero everywhere, the RGB output will look gray or dull.

### Error: Training Loss Decreases But Images Look Bad

This is common.

Reasons:

- MSE can reward dull average colors
- Pixel loss does not understand semantic realism
- Dataset may be too diverse for a small model
- Model may lack skip connections

Solution:

- Compare visual outputs, not just loss.
- Try L1 loss.
- Use a U-Net architecture.
- Use perceptual or adversarial losses later.

---

# 17. Inference On A New Image

Inference means using a trained model to colorize an unseen image.

## Inference Function

```python
import cv2
import numpy as np
import torch


def colorize_image(model, image_path, device, size=(256, 256)):
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    original_size = (rgb.shape[1], rgb.shape[0])
    rgb_resized = cv2.resize(rgb, size)

    lab = cv2.cvtColor(rgb_resized, cv2.COLOR_RGB2LAB).astype("float32")
    l = lab[:, :, 0] / 255.0

    l_tensor = torch.from_numpy(l).unsqueeze(0).unsqueeze(0).float().to(device)

    model.eval()
    with torch.no_grad():
        pred_ab = model(l_tensor)

    pred_ab = pred_ab.squeeze(0).cpu().numpy()
    l_np = l_tensor.squeeze(0).cpu().numpy()

    colorized_rgb = lab_to_rgb(l_np, pred_ab)
    colorized_rgb = cv2.resize(colorized_rgb, original_size)

    return colorized_rgb
```

## Display Result

```python
import matplotlib.pyplot as plt

colorized = colorize_image(model, "test_image.jpg", device)

plt.imshow(colorized)
plt.axis("off")
plt.show()
```

## Save Result

```python
colorized_bgr = cv2.cvtColor(colorized, cv2.COLOR_RGB2BGR)
cv2.imwrite("colorized_output.jpg", colorized_bgr)
```

## Important Inference Note

During inference, if you use a color image as input, the code extracts its `L` channel. That simulates grayscale input.

For a true grayscale image, you can convert it to RGB first:

```python
gray = cv2.imread("gray_photo.jpg", cv2.IMREAD_GRAYSCALE)
rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
```

Then continue with LAB conversion.

---

# 18. Evaluation And Improvement Basics

Evaluating colorization is tricky.

Why?

Because there may be multiple correct colors.

A car in grayscale could validly be red, blue, white, or black.

So numerical metrics are useful, but not enough.

## Evaluation Methods

Use both:

- Quantitative evaluation
- Qualitative evaluation

## Quantitative Metrics

### Validation Loss

Tracks how close predicted `ab` is to real `ab`.

Useful for training progress.

But low loss does not always mean beautiful colorization.

### PSNR

PSNR means Peak Signal-to-Noise Ratio.

It compares pixel-level similarity.

Higher is generally better.

But for colorization, PSNR may favor safe, dull outputs.

### SSIM

SSIM means Structural Similarity Index.

It compares structural similarity between images.

It is useful, but still does not fully judge color realism.

## Qualitative Evaluation

Create a visual grid:

```text
Original color image | Grayscale input | Model colorized image
```

This is the most important evaluation for learners.

## Visual Evaluation Code

```python
import matplotlib.pyplot as plt


def show_colorization_result(original_rgb, gray_l, colorized_rgb):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(original_rgb)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(gray_l, cmap="gray")
    plt.title("Input L")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(colorized_rgb)
    plt.title("Colorized")
    plt.axis("off")

    plt.show()
```

## What To Look For

Check:

- Are large regions colored?
- Are colors bleeding outside object boundaries?
- Are skin tones unrealistic?
- Is the whole image brown/gray?
- Does sky/grass/water receive plausible color?
- Are edges preserved?
- Does the model fail on unusual objects?

---

# 19. Handling Color Ambiguity

Color ambiguity is the biggest conceptual challenge in image colorization.

The model may not know the true color from grayscale alone.

Example:

```text
Input:
  Grayscale flower

Possible outputs:
  Red flower
  Yellow flower
  Purple flower
  White flower
```

All may be visually valid.

## Why MSE Produces Dull Colors

Suppose the correct color could be red or blue.

MSE encourages the model to predict an average between possible answers.

Average colors often look:

- Brown
- Gray
- Desaturated
- Muddy

This is why baseline CNN outputs may look dull.

## How Advanced Methods Help

Later methods improve this:

- U-Net preserves details with skip connections.
- Classification-based color prediction can reduce averaging.
- GANs encourage realistic-looking colors.
- Perceptual loss encourages visual quality.
- Pretrained models use knowledge from large datasets.

For Part 1, understand the limitation clearly:

> A simple CNN with MSE is a baseline, not the final state of the art.

That is okay. A good baseline is how serious projects begin.

---

# 20. Master Debugging Guide For CNN Colorization

This section is your field checklist.

When something goes wrong, do not guess randomly. Debug layer by layer.

## Step 1: Verify Image Loading

```python
image = cv2.imread(image_path)
print(image is None)
print(image.shape if image is not None else "No image")
```

If image is `None`, fix the path first.

## Step 2: Verify Color Order

```python
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
plt.imshow(rgb)
plt.show()
```

If colors look wrong here, all later results will be wrong.

## Step 3: Verify LAB Reconstruction Without Model

```python
l, ab = preprocess_image("sample.jpg")
reconstructed = lab_to_rgb(l, ab)

plt.imshow(reconstructed)
plt.axis("off")
plt.show()
```

If this fails, preprocessing or reconstruction is wrong.

## Step 4: Verify Dataset Shapes

```python
l, ab = train_dataset[0]
print(l.shape)
print(ab.shape)
print(l.dtype)
print(ab.dtype)
```

Expected:

```text
torch.Size([1, 256, 256])
torch.Size([2, 256, 256])
torch.float32
torch.float32
```

## Step 5: Verify Batch Shapes

```python
l_batch, ab_batch = next(iter(train_loader))
print(l_batch.shape)
print(ab_batch.shape)
```

Expected:

```text
N x 1 x 256 x 256
N x 2 x 256 x 256
```

## Step 6: Verify Model Output Shape

```python
pred_ab = model(l_batch.to(device))
print(pred_ab.shape)
```

Expected:

```text
N x 2 x 256 x 256
```

## Step 7: Verify Value Ranges

```python
print("L:", l_batch.min().item(), l_batch.max().item())
print("ab:", ab_batch.min().item(), ab_batch.max().item())
print("pred:", pred_ab.min().item(), pred_ab.max().item())
```

Expected:

```text
L: 0 to 1
ab: roughly -1 to 1
pred: -1 to 1 because of tanh
```

## Step 8: Overfit One Small Batch

This is a powerful debugging method.

Try training on only one batch for many iterations.

```python
l_batch, ab_batch = next(iter(train_loader))
l_batch = l_batch.to(device)
ab_batch = ab_batch.to(device)

model = SimpleColorizationCNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.MSELoss()

for step in range(300):
    pred_ab = model(l_batch)
    loss = criterion(pred_ab, ab_batch)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 50 == 0:
        print(step, loss.item())
```

If the model cannot overfit one batch, something is wrong.

Possible causes:

- Model too weak
- Learning rate wrong
- Data pipeline broken
- Output and target ranges mismatch
- Loss not connected to model output

## Step 9: Compare Original Target And Prediction

Take one sample and reconstruct:

```python
sample_l = l_batch[0].detach().cpu().numpy()
target_ab = ab_batch[0].detach().cpu().numpy()
pred_ab = model(l_batch[:1])[0].detach().cpu().numpy()

target_rgb = lab_to_rgb(sample_l, target_ab)
pred_rgb = lab_to_rgb(sample_l, pred_ab)
```

Display both:

```python
plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.imshow(target_rgb)
plt.title("Target")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(pred_rgb)
plt.title("Prediction")
plt.axis("off")

plt.show()
```

## Step 10: Keep A Debug Log

For serious projects, write down:

```text
Date:
Dataset:
Image size:
Batch size:
Model:
Loss:
Learning rate:
Epochs:
Train loss:
Val loss:
Visual quality:
Main problem:
Next experiment:
```

This helps you learn like a real machine learning practitioner.

---

# 21. Common Errors And Solutions Table

| Problem | Likely Cause | Solution |
|---|---|---|
| Image is `None` | Wrong file path | Print path, check file exists |
| Image colors look blue | BGR/RGB confusion | Convert BGR to RGB before display |
| Shape mismatch in loss | Output and target sizes differ | Print shapes, fix model upsampling |
| CUDA out of memory | Batch/image/model too large | Reduce batch size or image size |
| Loss becomes `nan` | Bad values or high learning rate | Check ranges, lower LR |
| Output is gray | Predicted `ab` near zero | Train longer, improve model, check reconstruction |
| Output has weird tint | Wrong LAB normalization | Verify normalize/denormalize logic |
| Training is very slow | CPU training or large images | Use GPU, reduce image size |
| DataLoader crashes | Corrupted image | Scan dataset before training |
| Validation loss worse than train | Overfitting | Add data, augmentation, simpler model |
| Good loss but poor color | MSE averaging | Try L1, U-Net, GAN, pretrained model |

---

# 22. Mini Project: Baseline CNN Colorizer

By the end of Part 1, learners should build this mini project.

## Project Goal

Build a CNN that takes a grayscale/L-channel image and predicts color channels.

## Required Files

```text
colorization_project/
  dataset/
    train/
    val/
    test/
  train.py
  model.py
  dataset.py
  inference.py
  utils.py
  outputs/
```

## What Each File Does

```text
dataset.py:
  Loads images and creates L/ab training pairs.

model.py:
  Defines SimpleColorizationCNN.

train.py:
  Trains and saves the model.

inference.py:
  Loads trained model and colorizes new images.

utils.py:
  Contains LAB reconstruction and visualization helpers.

outputs/:
  Stores colorized result images.
```

## Success Criteria

The project is successful if:

- Images load correctly.
- Dataset returns correct tensor shapes.
- Model output shape matches target.
- Training loss decreases.
- Model can colorize test images.
- Learner can explain why outputs may be dull.
- Learner can debug common failures.

## Portfolio Explanation

Learners can explain the project like this:

> I built an image colorization model using LAB color space. The model receives the L channel, which contains brightness and structure, and predicts the a and b channels, which contain color information. I trained a CNN using MSE loss and reconstructed the RGB image by combining the original L channel with the predicted color channels.

This explanation is simple, correct, and interview-friendly.

---

# 23. What Part 1 Has Taught You

You now understand:

- What image colorization is
- Why colorization is ambiguous
- How images are represented as arrays and tensors
- Difference between grayscale, RGB, BGR, and LAB
- Why LAB is useful for colorization
- How to preprocess images
- How to build a PyTorch dataset
- How to create a baseline CNN
- How to train and validate the model
- How to run inference
- How to debug common problems

This is a strong foundation.

Part 2 will turn this foundation into a more production-ready and advanced project.

---

# 24. Part 2 Preview

Part 2 will cover:

- Upgrading baseline CNN to U-Net
- Skip connections for sharper outputs
- Better losses: L1, perceptual loss, combined losses
- GAN-based image colorization
- Pix2Pix-style training
- GAN debugging master guide
- Pretrained colorization models
- OpenCV DNN pretrained colorizer
- Real-time webcam colorization
- Streamlit or FastAPI app
- Production inference wrapper
- Model packaging
- Final capstone project
- Presentation and portfolio report

Recommended next step:

Review Part 1, then confirm and I will create Part 2 as the advanced and production-ready continuation.

