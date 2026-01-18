# Semantic Morphing of Handwritten Digits via Latent Space Interpolation(Version 1.0)

This project implements a **generative AI system** that performs structural transitions between handwritten digits using a **Variational Autoencoder (VAE)**.

Unlike traditional alpha-blending (cross-fading), which produces ghosting artifacts, this approach interpolates in **latent space**, ensuring that intermediate frames represent *plausible handwritten digits*. As a result, ink strokes bend, stretch, and reshape naturally during the transition.

---

##  Methodology: The Semantic Approach

### Dimensionality Reduction (Encoding)
- Each MNIST digit image (`28 × 28 = 784` dimensions) is encoded into a low-dimensional latent vector.
- The encoder captures **structural features** rather than raw pixel values.

### Manifold Interpolation
- A smooth mathematical path is computed between two latent vectors (source → target).
- Because the VAE enforces a continuous latent space, **every interpolated point corresponds to a valid handwritten digit**.

### Generative Reconstruction (Decoding)
- The decoder converts intermediate latent vectors back into `28 × 28` pixel images.
- This produces a smooth semantic morph instead of a visual cross-fade.

---

##  Getting Started

### 1. Installation and Running The Project

```bash
git clone https://github.com/YOUR_USERNAME/digit-transformer.git
cd digit-transformer

python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install torch torchvision numpy imageio matplotlib


2. Training the Model

Train the VAE on the MNIST dataset:

python train.py


Dataset is downloaded to data/

Trained weights are saved to models/vae_mnist.pth

3. Generating Single-Digit Morphs

Edit SOURCE_DIGIT and TARGET_DIGIT in morph.py

Run:

python morph.py


This generates a sequence of intermediate images showing a smooth semantic transition.

4. Generating Double-Digit Morphs (Stretch Goal)

Morph multi-digit numbers such as "23" → "56":

python double_morph.py


Each digit is interpolated independently in latent space and horizontally stitched.
