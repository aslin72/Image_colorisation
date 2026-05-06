# Image Colorization Master Guide

## Part 2: Advanced Models, Pretrained Systems, Real-Time Apps, And Production Readiness

Part 1 built the foundation:

- Image representation
- RGB/BGR/LAB color spaces
- OpenCV preprocessing
- PyTorch dataset creation
- Baseline CNN colorization
- Training, inference, evaluation, and debugging

Part 2 turns that foundation into stronger project work.

In this part, you will learn:

- How to improve the baseline CNN
- Why U-Net is powerful for image colorization
- How to use better loss functions
- How GAN-based colorization works
- How to debug unstable GAN training
- How to use pretrained colorization models
- How to build real-time and app-based colorization systems
- How to prepare a final production-ready capstone project

The goal is not just to make a model run. The goal is to understand how to build, improve, debug, explain, and present an image colorization system like a serious data science practitioner.

---

# 1. From Baseline CNN To Better Colorization

The baseline CNN from Part 1 is useful because it teaches the full workflow.

But it has limitations:

- Colors may look dull.
- Object boundaries may be blurry.
- Small details may disappear.
- Model may predict safe average colors.
- Output may look brown, gray, or desaturated.

This is normal.

A simple CNN trained with MSE loss often learns the safest average answer. Since many colors are possible for the same grayscale input, the model avoids strong color decisions.

## The Main Problems To Solve

To improve colorization, we need to handle:

```text
Problem 1:
  Preserve image structure and fine details.

Problem 2:
  Predict realistic and confident colors.

Problem 3:
  Avoid color bleeding across object boundaries.

Problem 4:
  Make inference reliable on real-world images.

Problem 5:
  Package the model into a usable project or app.
```

## Improvement Roadmap

We will improve the project in stages:

```text
Stage 1:
  Upgrade CNN to U-Net.

Stage 2:
  Improve loss functions.

Stage 3:
  Try pretrained models.

Stage 4:
  Learn GAN-based colorization.

Stage 5:
  Build an app or API.

Stage 6:
  Prepare final capstone and presentation.
```

---

# 2. Why U-Net Helps In Colorization

U-Net is an encoder-decoder architecture with skip connections.

It was originally popular in medical image segmentation, but it is also powerful for image-to-image tasks like:

- Colorization
- Segmentation
- Denoising
- Super-resolution
- Image translation

## Encoder-Decoder Problem

In a normal encoder-decoder CNN:

```text
Input image -> encoder -> compressed features -> decoder -> output image
```

The encoder compresses the image. This helps the model understand high-level context, but it may lose fine details.

For colorization, fine details matter:

- Edges
- Textures
- Hair
- Object boundaries
- Small objects
- Thin lines

If the model loses these details, the output becomes blurry or colors bleed.

## U-Net Solution: Skip Connections

U-Net sends feature maps from the encoder directly to matching decoder layers.

Simple view:

```text
Encoder layer 1 -> skip -> Decoder layer 1
Encoder layer 2 -> skip -> Decoder layer 2
Encoder layer 3 -> skip -> Decoder layer 3
```

The decoder receives both:

- High-level semantic understanding
- Low-level spatial details

This makes output sharper.

## U-Net Mental Model

Think of it like this:

```text
Encoder:
  "What is in the image?"

Skip connections:
  "Where exactly are the edges and details?"

Decoder:
  "Use both pieces of information to paint the color."
```

---

# 3. U-Net Colorization Model In PyTorch

Our U-Net will:

- Take `L` channel as input
- Predict `a/b` channels
- Use `tanh` output because `ab` target is normalized to `-1` to `1`

## Building Blocks

```python
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)
```

## Code Explanation

```python
nn.Conv2d(...)
```

Learns spatial features.

```python
nn.BatchNorm2d(...)
```

Stabilizes training by normalizing feature maps.

```python
nn.ReLU(inplace=True)
```

Adds non-linearity so the model can learn complex patterns.

## U-Net Model

```python
class UNetColorizer(nn.Module):
    def __init__(self):
        super().__init__()

        self.enc1 = ConvBlock(1, 64)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ConvBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = ConvBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(256, 512)

        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(128, 64)

        self.output = nn.Sequential(
            nn.Conv2d(64, 2, kernel_size=1),
            nn.Tanh()
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))

        b = self.bottleneck(self.pool3(e3))

        d3 = self.up3(b)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return self.output(d1)
```

## Test The Model

```python
model = UNetColorizer()
dummy = torch.randn(4, 1, 256, 256)
output = model(dummy)
print(output.shape)
```

Expected:

```text
torch.Size([4, 2, 256, 256])
```

## Common U-Net Error: Concatenation Shape Mismatch

Error:

```text
Sizes of tensors must match except in dimension 1
```

Cause:

The decoder feature map and encoder skip feature map have different height/width.

Common reasons:

- Input size not divisible by total downsampling factor
- Rounding during pooling
- Wrong padding
- Wrong upsampling scale

Fix:

Use input sizes divisible by `8`, `16`, or `32`.

For this model:

```text
256 x 256 works well
128 x 128 works well
224 x 224 may work depending on architecture
```

Debug:

```python
print(d3.shape, e3.shape)
print(d2.shape, e2.shape)
print(d1.shape, e1.shape)
```

---

# 4. Training U-Net For Colorization

The training pipeline remains mostly the same as Part 1.

Only the model changes:

```python
model = UNetColorizer().to(device)
```

## Recommended Starting Settings

```python
batch_size = 4
image_size = (256, 256)
learning_rate = 1e-4
num_epochs = 30
loss = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
```

Why batch size `4`?

U-Net is larger than the simple CNN, so it needs more memory.

Why L1 loss?

L1 often gives sharper results than MSE for image tasks.

## L1 Loss Vs MSE Loss

MSE:

```text
Strongly punishes large errors.
Can encourage averaged, smooth outputs.
```

L1:

```text
Punishes absolute error.
Often preserves sharper image details.
```

For image colorization, L1 is usually a better first upgrade.

## Combined Loss

You can combine L1 and MSE:

```python
l1_loss = nn.L1Loss()
mse_loss = nn.MSELoss()

def combined_loss(pred_ab, target_ab):
    return 0.8 * l1_loss(pred_ab, target_ab) + 0.2 * mse_loss(pred_ab, target_ab)
```

This gives the stability of MSE and the sharper behavior of L1.

## Training Loop

```python
for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0

    for l, ab in train_loader:
        l = l.to(device)
        ab = ab.to(device)

        pred_ab = model(l)
        loss = combined_loss(pred_ab, ab)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss = train_loss / len(train_loader)
    val_loss = validate(model, val_loader, combined_loss, device)

    print(f"Epoch {epoch + 1}: Train {train_loss:.4f}, Val {val_loss:.4f}")
```

## Save Best Model

Do not only save the final model. Save the best validation model.

```python
best_val_loss = float("inf")

for epoch in range(num_epochs):
    train_loss = train_one_epoch(model, train_loader, combined_loss, optimizer, device)
    val_loss = validate(model, val_loader, combined_loss, device)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_unet_colorizer.pth")
        print("Saved best model")

    print(f"Epoch {epoch + 1}: Train {train_loss:.4f}, Val {val_loss:.4f}")
```

## Common U-Net Training Problems

### Problem: CUDA Out Of Memory

Fix:

- Reduce batch size to `2` or `1`
- Use `128 x 128` images for experiments
- Remove one encoder/decoder level
- Use mixed precision training if advanced

### Problem: Output Looks Patchy

Possible causes:

- Not enough training
- Dataset too small
- Learning rate too high
- Upsampling artifacts

Fix:

- Train longer
- Lower learning rate
- Try bilinear upsampling plus convolution instead of transposed convolution

### Problem: Good Training, Bad Validation

Cause:

- Overfitting

Fix:

- Add more data
- Use augmentation
- Reduce model size
- Use early stopping

---

# 5. Data Augmentation For Better Generalization

Data augmentation creates modified versions of training images.

It helps the model generalize to new images.

Useful augmentations:

- Horizontal flip
- Random crop
- Slight brightness changes
- Slight contrast changes
- Small rotation
- Blur/noise augmentation for old-photo use cases

Avoid heavy augmentations that create unrealistic colors or destroy structure.

## Simple Augmentation With Torchvision

For colorization, be careful. You must apply spatial augmentation before converting to LAB, so `L` and `ab` remain aligned.

Example:

```python
from PIL import Image
from torchvision import transforms


train_transform = transforms.Compose([
    transforms.Resize((286, 286)),
    transforms.RandomCrop((256, 256)),
    transforms.RandomHorizontalFlip(p=0.5),
])
```

In your dataset:

```python
pil_image = Image.open(image_path).convert("RGB")
pil_image = train_transform(pil_image)
rgb = np.array(pil_image)
```

Then convert RGB to LAB.

## Why Not Augment L And ab Separately?

Because they must stay pixel-aligned.

Bad:

```text
Flip L but not ab
Crop ab differently from L
Rotate input but not target
```

This destroys training because the model is asked to predict a target that no longer matches the input.

## Debug Augmentation

Always visualize augmented samples:

```python
l, ab = train_dataset[0]
rgb = lab_to_rgb(l.numpy(), ab.numpy())

plt.imshow(rgb)
plt.axis("off")
plt.show()
```

If the image looks distorted or wrong, fix augmentation before training.

---

# 6. Perceptual Loss Introduction

Pixel losses compare pixels directly.

But humans judge images by visual structure and realism, not only pixel difference.

Perceptual loss compares high-level features extracted by a pretrained network, commonly VGG.

## Simple Idea

```text
Predicted image -> VGG feature extractor -> features
Target image    -> VGG feature extractor -> features

Loss = difference between features
```

This can encourage visually meaningful results.

## When To Use It

Use perceptual loss when:

- Pixel loss produces dull images
- You want better visual quality
- You have enough training stability

Avoid it in the very first baseline because:

- It adds complexity
- It needs RGB reconstruction during training
- It may slow training

## Practical Recommendation

For this course path:

```text
Beginner:
  MSE

Improved:
  L1 or L1 + MSE

Advanced:
  L1 + perceptual loss

GAN:
  L1 + adversarial loss
```

---

# 7. GAN-Based Image Colorization

GAN means Generative Adversarial Network.

A GAN has two networks:

```text
Generator:
  Creates fake output.

Discriminator:
  Judges whether output looks real or fake.
```

For image colorization:

```text
Generator:
  Takes L channel and predicts ab channels.

Discriminator:
  Looks at image pairs and decides whether the color image is real or generated.
```

## Why GANs Help

Pixel losses often create safe average colors.

GAN loss encourages outputs that look realistic to the discriminator.

This can produce:

- Richer colors
- Sharper edges
- More realistic textures
- Less muddy output

But GANs are harder to train.

## Pix2Pix-Style Colorization

Pix2Pix is an image-to-image translation method.

It learns a mapping:

```text
Input image -> output image
```

For colorization:

```text
L channel -> ab channels
```

Pix2Pix commonly uses:

- U-Net generator
- PatchGAN discriminator
- Adversarial loss
- L1 reconstruction loss

## GAN Training Concept

```text
1. Train discriminator:
   Real pair: L + real ab
   Fake pair: L + generated ab
   Discriminator learns to distinguish real from fake.

2. Train generator:
   Generate fake ab from L.
   Try to fool discriminator.
   Also stay close to real ab using L1 loss.
```

---

# 8. GAN Architecture For Colorization

## Generator

Use U-Net generator:

```python
generator = UNetColorizer()
```

The generator predicts:

```text
L -> fake ab
```

## PatchGAN Discriminator

Instead of judging the whole image as one real/fake score, PatchGAN judges patches.

This helps it focus on local realism.

Input to discriminator:

```text
L + ab
```

That means:

```text
1 L channel + 2 ab channels = 3 channels
```

## Discriminator Code

```python
class PatchDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1)
        )

    def forward(self, l, ab):
        x = torch.cat([l, ab], dim=1)
        return self.model(x)
```

## Code Explanation

```python
torch.cat([l, ab], dim=1)
```

Combines input and color channels:

```text
L shape:  N x 1 x H x W
ab shape: N x 2 x H x W
Combined: N x 3 x H x W
```

```python
nn.LeakyReLU(0.2)
```

Common activation for discriminators.

```python
output shape
```

The discriminator output is not one number. It is a grid of real/fake patch scores.

---

# 9. GAN Losses

GAN colorization usually combines:

```text
Adversarial loss:
  Makes generated images look realistic.

L1 loss:
  Keeps generated color close to ground truth.
```

## Loss Setup

```python
adversarial_loss = nn.BCEWithLogitsLoss()
l1_loss = nn.L1Loss()
lambda_l1 = 100
```

Why `BCEWithLogitsLoss`?

Because the discriminator output is raw logits. This loss applies sigmoid internally in a numerically stable way.

Why `lambda_l1 = 100`?

Pix2Pix-style models often give strong weight to L1 loss so the output stays aligned with the target.

## Discriminator Training Step

```python
def train_discriminator(discriminator, generator, l, real_ab, optimizer_d, device):
    fake_ab = generator(l).detach()

    real_logits = discriminator(l, real_ab)
    fake_logits = discriminator(l, fake_ab)

    real_labels = torch.ones_like(real_logits, device=device)
    fake_labels = torch.zeros_like(fake_logits, device=device)

    real_loss = adversarial_loss(real_logits, real_labels)
    fake_loss = adversarial_loss(fake_logits, fake_labels)
    d_loss = 0.5 * (real_loss + fake_loss)

    optimizer_d.zero_grad()
    d_loss.backward()
    optimizer_d.step()

    return d_loss.item()
```

## Generator Training Step

```python
def train_generator(discriminator, generator, l, real_ab, optimizer_g):
    fake_ab = generator(l)
    fake_logits = discriminator(l, fake_ab)

    real_labels = torch.ones_like(fake_logits)

    gan_loss = adversarial_loss(fake_logits, real_labels)
    reconstruction_loss = l1_loss(fake_ab, real_ab)
    g_loss = gan_loss + lambda_l1 * reconstruction_loss

    optimizer_g.zero_grad()
    g_loss.backward()
    optimizer_g.step()

    return g_loss.item(), gan_loss.item(), reconstruction_loss.item()
```

## Why Detach Fake Images For Discriminator?

```python
fake_ab = generator(l).detach()
```

When training the discriminator, we do not want to update the generator.

`detach()` stops gradients from flowing into the generator.

## GAN Training Loop

```python
generator = UNetColorizer().to(device)
discriminator = PatchDiscriminator().to(device)

optimizer_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))

for epoch in range(num_epochs):
    for l, real_ab in train_loader:
        l = l.to(device)
        real_ab = real_ab.to(device)

        d_loss = train_discriminator(
            discriminator, generator, l, real_ab, optimizer_d, device
        )

        g_loss, gan_part, l1_part = train_generator(
            discriminator, generator, l, real_ab, optimizer_g
        )

    print(
        f"Epoch {epoch + 1} "
        f"D Loss: {d_loss:.4f} "
        f"G Loss: {g_loss:.4f} "
        f"GAN: {gan_part:.4f} "
        f"L1: {l1_part:.4f}"
    )
```

---

# 10. Master Debugging Guide For GAN Colorization

GANs can fail in many ways. This section is important.

Do not debug GANs only by looking at the final image. Watch losses, predictions, value ranges, and training balance.

## Problem 1: Discriminator Becomes Too Strong

Symptoms:

- Discriminator loss becomes very low.
- Generator loss becomes very high.
- Generated images remain poor.
- Generator cannot fool discriminator at all.

Cause:

The discriminator learns faster than the generator.

Solutions:

- Lower discriminator learning rate.
- Train generator more often than discriminator.
- Use label smoothing.
- Reduce discriminator size.

Example:

```python
optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=1e-4, betas=(0.5, 0.999))
optimizer_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
```

## Problem 2: Generator Ignores GAN Loss

Symptoms:

- Images look similar to L1-only model.
- Colors are dull.
- GAN loss has little visible effect.

Cause:

L1 weight may be too high.

Solution:

Try:

```python
lambda_l1 = 50
```

But be careful. If L1 is too low, structure may become unrealistic.

## Problem 3: Generator Produces Wild Unrealistic Colors

Symptoms:

- Oversaturated colors
- Strange color patches
- Skin becomes red/green
- Sky becomes unnatural

Possible causes:

- L1 weight too low
- Discriminator too weak
- Learning rate too high
- Dataset too small or inconsistent

Fix:

```python
lambda_l1 = 100
optimizer_g = torch.optim.Adam(generator.parameters(), lr=1e-4, betas=(0.5, 0.999))
```

## Problem 4: Mode Collapse

Mode collapse means the generator produces similar outputs for many different inputs.

Symptoms:

- Same color palette for every image
- Repeated brown/blue tint
- Little variation across outputs

Fix:

- Use more diverse data
- Lower learning rates
- Balance generator/discriminator
- Add stronger reconstruction loss
- Save visual samples every epoch to detect early

## Problem 5: Checkerboard Artifacts

Symptoms:

- Grid-like patterns
- Repeating square artifacts
- Strange texture from upsampling

Cause:

Transposed convolutions can create uneven overlap.

Fix:

Use interpolation followed by convolution:

```python
self.up = nn.Sequential(
    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
    nn.ReLU(inplace=True)
)
```

## Problem 6: Losses Look Fine But Images Are Bad

GAN losses are not always intuitive.

Do this:

- Save sample images every epoch.
- Compare same validation images over time.
- Watch `pred_ab.min()`, `pred_ab.max()`, and `pred_ab.mean()`.
- Compare L1-only U-Net vs GAN output.
- Do not choose model only by GAN loss.

## GAN Debug Checklist

Before blaming the architecture, check:

```text
Data:
  Are L and ab aligned?
  Are values normalized correctly?
  Are images visually reconstructed correctly without model?

Generator:
  Does output shape match target?
  Does output range match tanh?
  Can it overfit a tiny dataset with L1 only?

Discriminator:
  Does it receive L + ab?
  Are real/fake labels correct?
  Are logits passed to BCEWithLogitsLoss?

Training:
  Are fake images detached during D training?
  Are G and D optimizers separate?
  Are learning rates balanced?
  Are sample images saved regularly?
```

---

# 11. Pretrained Colorization Models

Training from scratch is educational, but pretrained models are often better for production demos.

Pretrained models are useful when:

- You have limited data
- You need fast results
- You want a strong demo
- You want to compare your custom model with a known baseline

## Pretrained Model Advantages

- Trained on large datasets
- Often produces better colors
- No long training required
- Useful for deployment prototypes

## Pretrained Model Limitations

- May fail on domain-specific images
- May produce historically inaccurate colors
- May be large or slow
- May require specific preprocessing
- May have licensing restrictions

## Important Production Note

Always check:

- Model license
- Required input format
- Expected image size
- Normalization
- Runtime dependencies
- Whether commercial use is allowed

---

# 12. OpenCV DNN Pretrained Colorization

OpenCV can run a pretrained deep learning colorization model based on Caffe files.

Common files:

```text
colorization_deploy_v2.prototxt
colorization_release_v2.caffemodel
pts_in_hull.npy
```

These files define:

```text
prototxt:
  model architecture

caffemodel:
  trained weights

pts_in_hull.npy:
  color cluster centers used by the model
```

## OpenCV DNN Colorization Code

```python
import cv2
import numpy as np


def load_opencv_colorizer(prototxt_path, model_path, points_path):
    net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)
    pts = np.load(points_path)

    class8 = net.getLayerId("class8_ab")
    conv8 = net.getLayerId("conv8_313_rh")

    pts = pts.transpose().reshape(2, 313, 1, 1)
    net.getLayer(class8).blobs = [pts.astype("float32")]
    net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]

    return net
```

## Colorize With OpenCV DNN

```python
def colorize_with_opencv_dnn(net, image_path):
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    bgr = bgr.astype("float32") / 255.0
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    l = lab[:, :, 0]
    h, w = bgr.shape[:2]

    resized = cv2.resize(bgr, (224, 224))
    resized_lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    resized_l = resized_lab[:, :, 0]
    resized_l -= 50

    net.setInput(cv2.dnn.blobFromImage(resized_l))
    ab = net.forward()[0, :, :, :].transpose((1, 2, 0))
    ab = cv2.resize(ab, (w, h))

    colorized_lab = np.concatenate((l[:, :, np.newaxis], ab), axis=2)
    colorized_bgr = cv2.cvtColor(colorized_lab, cv2.COLOR_LAB2BGR)
    colorized_bgr = np.clip(colorized_bgr, 0, 1)

    return (255 * colorized_bgr).astype("uint8")
```

## Save Output

```python
net = load_opencv_colorizer(
    "colorization_deploy_v2.prototxt",
    "colorization_release_v2.caffemodel",
    "pts_in_hull.npy"
)

output = colorize_with_opencv_dnn(net, "old_photo.jpg")
cv2.imwrite("opencv_colorized.jpg", output)
```

## OpenCV DNN Debugging

### Error: Cannot Open `.prototxt` Or `.caffemodel`

Cause:

- Wrong file path
- File not downloaded
- File name mismatch

Fix:

```python
from pathlib import Path

for path in [prototxt_path, model_path, points_path]:
    print(path, Path(path).exists())
```

### Error: Layer Name Not Found

Cause:

- Different model version
- Wrong prototxt file

Fix:

Check layer names:

```python
print(net.getLayerNames())
```

### Problem: Output Looks Desaturated

Possible causes:

- Model limitation
- Input image is low quality
- Image domain differs from training data
- Old photo has noise, scratches, or low contrast

Fix:

- Enhance contrast before colorization
- Denoise lightly
- Try another pretrained model
- Post-process saturation carefully

### Problem: Output Has Strange Colors

Possible causes:

- Wrong input scaling
- Wrong LAB conversion
- BGR/RGB confusion
- Incorrect `pts_in_hull.npy`

Debug:

```python
print(bgr.min(), bgr.max())
print(lab.min(), lab.max())
print(ab.min(), ab.max())
```

---

# 13. Real-Time Image Colorization

Real-time colorization means processing frames quickly enough for interactive use.

Examples:

- Webcam colorization
- Live camera demo
- Video file colorization
- Streamlit upload preview

## Real-Time Challenges

Real-time systems must handle:

- Latency
- Frame size
- Model speed
- CPU vs GPU
- Memory use
- Display performance

## Simple Webcam Colorization Structure

```python
import cv2

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # frame is BGR from OpenCV webcam
    # preprocess frame
    # run model
    # reconstruct color output
    # show result

    cv2.imshow("Colorized", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
```

## Real-Time Optimization Tips

Use:

- Smaller input size: `128 x 128` or `224 x 224`
- GPU if available
- `torch.no_grad()`
- `model.eval()`
- Frame skipping if needed
- Resize output back to display size

Example:

```python
with torch.no_grad():
    pred_ab = model(l_tensor)
```

## Common Real-Time Problems

### Problem: Webcam Is Too Slow

Fix:

- Reduce model size
- Reduce frame size
- Process every second or third frame
- Use GPU
- Avoid plotting libraries during webcam loop

### Problem: Display Freezes

Cause:

- Heavy model inference blocks frame reading
- `cv2.waitKey` missing or wrong
- Huge frame processing

Fix:

```python
if cv2.waitKey(1) & 0xFF == ord("q"):
    break
```

### Problem: Colors Flicker Between Frames

Cause:

- Each frame is processed independently
- Model predictions vary frame to frame

Fix:

- Smooth predictions over time
- Use video-specific models for advanced work
- Apply temporal averaging

Simple smoothing idea:

```python
smoothed_ab = 0.8 * previous_ab + 0.2 * current_ab
```

---

# 14. Building A Streamlit Colorization App

Streamlit is good for fast demos.

It is beginner-friendly and excellent for portfolio projects.

## Install

```bash
pip install streamlit
```

## App Structure

```text
app.py
models/
  best_unet_colorizer.pth
sample_images/
outputs/
```

## Streamlit App Code

```python
import streamlit as st
from PIL import Image
import numpy as np
import torch


st.set_page_config(page_title="Image Colorization", layout="wide")

st.title("Image Colorization Demo")

uploaded_file = st.file_uploader(
    "Upload a grayscale or color image",
    type=["jpg", "jpeg", "png"]
)

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNetColorizer().to(device)
    model.load_state_dict(torch.load("models/best_unet_colorizer.pth", map_location=device))
    model.eval()
    return model, device


if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    model, device = load_model()

    # Convert PIL image to model input, run inference, reconstruct output.
    colorized = run_colorization(model, image, device)

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Input", use_container_width=True)

    with col2:
        st.image(colorized, caption="Colorized", use_container_width=True)
```

## What Is Missing Here?

The function below must be implemented using your preprocessing and reconstruction utilities:

```python
run_colorization(model, image, device)
```

It should:

```text
1. Convert PIL RGB image to NumPy
2. Resize
3. Convert RGB to LAB
4. Extract L
5. Run model
6. Reconstruct RGB
7. Return final image
```

## Streamlit Debugging

### Error: Model Class Not Defined

Cause:

You loaded weights but did not define/import the model architecture.

Fix:

```python
from model import UNetColorizer
```

### Error: Size Mismatch When Loading Weights

Cause:

Your model architecture is different from the saved model.

Fix:

- Use the exact same model class.
- Do not rename or change layer sizes after training.

### Problem: App Reloads Model Every Time

Fix:

Use:

```python
@st.cache_resource
```

### Problem: Uploaded Image Looks Different

Cause:

- PIL uses RGB
- OpenCV uses BGR

Fix:

Keep one consistent path. If using PIL in Streamlit, convert to RGB and then NumPy.

---

# 15. Building A FastAPI Colorization API

FastAPI is useful when you want a backend service.

Use FastAPI when:

- You want an API endpoint
- A frontend will call the model
- You want batch or service deployment
- You want a production-style architecture

## Install

```bash
pip install fastapi uvicorn python-multipart
```

## Basic API Code

```python
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
from PIL import Image
import io
import torch


app = FastAPI(title="Image Colorization API")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNetColorizer().to(device)
model.load_state_dict(torch.load("models/best_unet_colorizer.pth", map_location=device))
model.eval()


@app.post("/colorize")
async def colorize(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    colorized = run_colorization(model, image, device)

    output_buffer = io.BytesIO()
    colorized.save(output_buffer, format="PNG")
    output_buffer.seek(0)

    return StreamingResponse(output_buffer, media_type="image/png")
```

## Run API

```bash
uvicorn app:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

## API Debugging

### Error: `python-multipart` Missing

Fix:

```bash
pip install python-multipart
```

### Error: Response Is Corrupted

Cause:

- Output buffer not reset

Fix:

```python
output_buffer.seek(0)
```

### Problem: API Slow On First Request

Cause:

- Model loading inside request handler

Fix:

Load model once globally at startup.

---

# 16. Production Inference Wrapper

Production code should be cleaner than notebook code.

Create an inference class:

```python
class ColorizationService:
    def __init__(self, model_path, device=None, size=(256, 256)):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.size = size
        self.model = UNetColorizer().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def colorize_pil(self, image):
        rgb = np.array(image.convert("RGB"))
        original_size = image.size

        lab = cv2.cvtColor(cv2.resize(rgb, self.size), cv2.COLOR_RGB2LAB).astype("float32")
        l = lab[:, :, 0] / 255.0

        l_tensor = torch.from_numpy(l).unsqueeze(0).unsqueeze(0).float().to(self.device)

        with torch.no_grad():
            pred_ab = self.model(l_tensor)

        pred_ab = pred_ab.squeeze(0).cpu().numpy()
        l_np = l_tensor.squeeze(0).cpu().numpy()

        colorized = lab_to_rgb(l_np, pred_ab)
        colorized = cv2.resize(colorized, original_size)

        return Image.fromarray(colorized)
```

## Why Use A Service Class?

It keeps code organized:

- Model loads once
- Device logic is centralized
- Preprocessing is consistent
- App/API can call one simple method

## Production Checklist

Before deployment, check:

- Model loads successfully
- Inference works on JPG and PNG
- Bad files return clear errors
- Large images do not crash server
- CPU inference is acceptable or GPU is configured
- Dependencies are pinned
- Output is deterministic enough for demo
- License allows intended use

---

# 17. Enhancing Output Quality

After colorization, post-processing can improve visual appearance.

Use post-processing carefully. It should enhance, not hide model failure.

## Saturation Boost

```python
def boost_saturation(rgb, factor=1.15):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype("float32")
    hsv[:, :, 1] *= factor
    hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
    return cv2.cvtColor(hsv.astype("uint8"), cv2.COLOR_HSV2RGB)
```

## Contrast Enhancement

```python
def enhance_contrast(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)

    enhanced_lab = cv2.merge([l, a, b])
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
```

## When Post-Processing Helps

Good use cases:

- Slightly dull output
- Low contrast old photo
- Small saturation improvement

Bad use cases:

- Model predicts wrong object colors
- Color bleeding is severe
- Output has random patches

Post-processing cannot fix a broken model pipeline.

---

# 18. Evaluation For Advanced Colorization

Advanced evaluation should include:

- Quantitative metrics
- Visual grids
- Human judgment
- Failure case analysis
- Speed and memory measurements

## Recommended Evaluation Grid

For every experiment, create:

```text
Original | L input | CNN baseline | U-Net | GAN | Pretrained
```

This makes improvement visible.

## Evaluation Report Template

```text
Experiment Name:
Model:
Dataset:
Image Size:
Loss:
Epochs:
Train Loss:
Validation Loss:
Average Inference Time:
Strengths:
Weaknesses:
Best Example:
Worst Example:
Next Improvement:
```

## Failure Categories

Classify failures:

```text
Color bleeding:
  Color crosses object boundaries.

Dull color:
  Output is mostly gray or brown.

Wrong semantic color:
  Sky green, skin purple, grass red.

Texture artifact:
  Checkerboard or patchy output.

Low-light failure:
  Model struggles with dark images.

Domain failure:
  Model fails on medical, satellite, anime, old photos, etc.
```

This is how you move from "it looks bad" to professional debugging.

---

# 19. Final Capstone Project

The final project should be more than a notebook.

It should feel like a complete image colorization system.

## Capstone Goal

Build an end-to-end image colorization project that compares:

- Baseline CNN
- Improved U-Net
- Optional GAN model
- Pretrained model

Then package the best approach into a demo app or API.

## Recommended Project Structure

```text
image_colorization_capstone/
  data/
    train/
    val/
    test/
  models/
    simple_cnn.py
    unet.py
    gan.py
  src/
    dataset.py
    train_cnn.py
    train_unet.py
    train_gan.py
    inference.py
    evaluate.py
    utils.py
  app/
    streamlit_app.py
    api.py
  outputs/
    comparisons/
    samples/
  reports/
    experiment_log.md
    final_report.md
  requirements.txt
  README.md
```

## Minimum Required Features

The capstone should include:

- Dataset preparation pipeline
- Baseline CNN training
- U-Net training
- Inference script
- Visual comparison output
- Error analysis section
- Demo app or API
- Clear README

## Optional Advanced Features

Add these if time allows:

- GAN training
- Pretrained model comparison
- Real-time webcam demo
- Batch folder colorization
- Docker deployment
- Model quantization
- Cloud deployment

---

# 20. Final Project README Structure

A strong README matters. It makes the project understandable.

Use this structure:

```markdown
# Image Colorization Project

## Overview
Briefly explain what the project does.

## Problem Statement
Explain grayscale-to-color prediction.

## Approach
Explain LAB color space and model choices.

## Models
- Baseline CNN
- U-Net
- GAN or pretrained model

## Dataset
Explain data source and preprocessing.

## Results
Show comparison images.

## How To Run
Include setup, training, and inference commands.

## Common Issues
List known errors and fixes.

## Future Improvements
Mention better datasets, perceptual loss, GAN tuning, deployment.
```

## Example Project Explanation

Use this as a learner-friendly explanation:

> This project colorizes grayscale images using deep learning. The image is converted to LAB color space, where the L channel contains brightness and the a/b channels contain color. The model receives the L channel and predicts the missing a/b channels. The predicted channels are combined with the original L channel and converted back to RGB.

## Interview Explanation

Use this in interviews:

> I treated image colorization as an image-to-image translation task. Instead of predicting RGB directly, I used LAB color space so the model could preserve luminance and focus on predicting chrominance. I started with a baseline CNN, improved it with U-Net skip connections, compared losses, and built an inference pipeline that reconstructs RGB outputs from predicted a/b channels.

---

# 21. Final Presentation Structure

A good final presentation should tell a clear story.

## Slide 1: Title

```text
Image Colorization Using Deep Learning
```

## Slide 2: Problem

Explain:

- Grayscale images lack color information
- Multiple valid colors may exist
- Goal is realistic color prediction

## Slide 3: Core Idea

Show:

```text
Input L channel -> Model -> predicted ab -> RGB output
```

## Slide 4: LAB Color Space

Explain:

- L = brightness
- a/b = color
- Model predicts only missing color channels

## Slide 5: Dataset And Preprocessing

Show:

- Dataset size
- Image size
- Train/validation/test split
- Preprocessing pipeline

## Slide 6: Baseline CNN

Explain:

- Architecture
- Loss
- Results
- Limitations

## Slide 7: U-Net Improvement

Explain:

- Skip connections
- Better detail preservation
- Results compared with baseline

## Slide 8: GAN Or Pretrained Extension

Explain:

- GAN for realism
- Pretrained model for strong inference
- Tradeoffs

## Slide 9: Results

Show comparison grid:

```text
Original | Grayscale | CNN | U-Net | Pretrained/GAN
```

## Slide 10: Debugging And Lessons

Mention:

- BGR/RGB issue
- LAB normalization
- Dull color from MSE
- GAN instability
- Shape mismatch errors

## Slide 11: Demo

Show:

- Streamlit app
- API
- Webcam demo
- Batch inference

## Slide 12: Future Work

Mention:

- Larger dataset
- Better pretrained encoder
- Perceptual loss
- Temporal video consistency
- Deployment optimization

---

# 22. Master Troubleshooting Reference

This section combines the most important debugging cases.

## Pretrained Model Issues

| Problem | Likely Cause | Fix |
|---|---|---|
| Model file not found | Wrong path | Check `Path.exists()` |
| Layer name error | Wrong prototxt/model pair | Use matching files |
| Output has wrong colors | BGR/RGB/LAB confusion | Print ranges and verify conversions |
| Very slow inference | CPU or large image | Resize input, use GPU if available |
| Model fails on old photos | Noise/domain gap | Denoise, enhance contrast, try another model |

## CNN/U-Net Issues

| Problem | Likely Cause | Fix |
|---|---|---|
| Output gray | Predicted `ab` near zero | Train longer, use L1, improve data |
| Shape mismatch | Wrong upsampling | Print tensor shapes |
| Blurry output | Weak model or MSE | Use U-Net and L1 |
| Color bleeding | Poor boundary preservation | Use skip connections, better data |
| Overfitting | Small dataset | Add augmentation, early stopping |

## GAN Issues

| Problem | Likely Cause | Fix |
|---|---|---|
| D too strong | Discriminator learns too fast | Lower D LR, train G more |
| G outputs wild colors | Weak reconstruction loss | Increase L1 weight |
| Mode collapse | Training imbalance | Tune LR, add data, monitor samples |
| Checkerboard patterns | Transposed conv artifacts | Use upsample + conv |
| Loss confusing | GAN losses are indirect | Use visual validation grids |

## Deployment Issues

| Problem | Likely Cause | Fix |
|---|---|---|
| App reloads model | Model loaded inside interaction | Cache/load once |
| API first request slow | Lazy model loading | Load model at startup |
| Uploaded image error | Invalid file | Validate file type and catch exceptions |
| Large image crash | Memory issue | Resize before inference |
| Different notebook/app output | Preprocessing mismatch | Use shared inference wrapper |

---

# 23. Production Mindset For Image Colorization

Production-ready does not mean perfect.

It means:

- The system runs reliably.
- Inputs are validated.
- Errors are understandable.
- Model behavior is documented.
- Inference pipeline is repeatable.
- Results can be evaluated.
- Limitations are known.

## A Production-Ready Colorization System Should Have

```text
Model:
  Saved weights and matching architecture.

Inference:
  One clean function or service class.

Preprocessing:
  Same logic used during training and inference.

Validation:
  Handles missing, corrupted, huge, and grayscale images.

Output:
  Saves or returns valid RGB images.

Monitoring:
  Logs inference time and failures.

Documentation:
  Explains setup, usage, model limitations, and examples.
```

## What To Say About Limitations

Good project reports are honest.

Mention:

- Colorization is ambiguous.
- Model predicts plausible colors, not guaranteed true historical colors.
- Performance depends on dataset.
- Old or damaged images may require restoration first.
- Real-time performance depends on hardware.

This honesty makes the project stronger, not weaker.

---

# 24. Learning Path Summary

If you teach this as a course, the best flow is:

```text
Lesson 1:
  Image basics, pixels, channels

Lesson 2:
  RGB/BGR/LAB and reconstruction

Lesson 3:
  Dataset preparation

Lesson 4:
  Baseline CNN

Lesson 5:
  Training and debugging

Lesson 6:
  U-Net improvement

Lesson 7:
  Better losses and augmentation

Lesson 8:
  GAN colorization

Lesson 9:
  Pretrained models

Lesson 10:
  App/API deployment

Lesson 11:
  Capstone build

Lesson 12:
  Presentation and portfolio polish
```

## What Learners Should Be Able To Do

After completing both parts, learners should be able to:

- Explain image colorization clearly
- Work with image arrays and tensor shapes
- Convert between RGB, BGR, grayscale, and LAB
- Build preprocessing pipelines
- Train a baseline CNN
- Improve it with U-Net
- Understand GAN-based colorization
- Use pretrained models
- Debug common failures
- Build a demo app or API
- Present the project professionally

---

# 25. Final Trainer Notes

Image colorization is not only a computer vision project. It is a complete learning journey.

It teaches learners how real deep learning projects behave:

- Data matters.
- Preprocessing matters.
- Shapes matter.
- Color spaces matter.
- Loss functions shape behavior.
- Visual quality and numeric loss are not the same.
- Debugging is a skill, not a side activity.
- A model is only useful when it can be used reliably.

The strongest way to learn this project is not to jump directly to GANs or pretrained models.

The strongest path is:

```text
Understand images.
Understand LAB.
Build the baseline.
Debug the baseline.
Improve with U-Net.
Compare with pretrained models.
Try GANs.
Package the final system.
Explain the work clearly.
```

That is the path from foundation to production-ready knowledge.

