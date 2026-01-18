import torch
import numpy as np
import imageio
from vae_model import VAE
from torchvision import datasets, transforms
import os

# 1. --- CONFIGURATION (EDIT THESE VALUES) ---
# For Single Digit: Use [3] and [8]
# For Double Digit: Use [2, 3] and [5, 6]
SOURCE_DIGITS = [4]  # Image A [cite: 12]
TARGET_DIGITS = [8]  # Image B [cite: 13]
STEPS = 30           # Number of intermediate frames (N) [cite: 14]
FPS = 15             # Speed of the GIF
# ---------------------------------------------

# 2. Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = VAE().to(device)
model.load_state_dict(torch.load('models/vae_mnist.pth')) # [cite: 30]
model.eval()

# 3. Dataset Access
transform = transforms.ToTensor()
test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True) # [cite: 24]

def get_digit_img(target_label):
    """Finds the first occurrence of a specific digit in the test set [cite: 12]"""
    for img, label in test_dataset:
        if label == target_label:
            return img
    return test_dataset[0][0]

# 4. Encoding Logic [cite: 32]
with torch.no_grad():
    # Encode all source digits into Latent Vectors A [cite: 33]
    mu_sources = [model.encode(get_digit_img(d).view(-1, 784).to(device))[0] for d in SOURCE_DIGITS]
    # Encode all target digits into Latent Vectors B [cite: 33]
    mu_targets = [model.encode(get_digit_img(d).view(-1, 784).to(device))[0] for d in TARGET_DIGITS]

# 5. Interpolation and Stitching [cite: 34]
ratios = np.linspace(0, 1, STEPS)
ratios = np.concatenate([ratios, ratios[::-1]]) # Seamless loop 
frames = []

print(f"Generating morph from {SOURCE_DIGITS} to {TARGET_DIGITS}...")

for alpha in ratios:
    digit_images = []
    for mu_a, mu_b in zip(mu_sources, mu_targets):
        # Latent Space Interpolation path [cite: 34]
        z = mu_a + alpha * (mu_b - mu_a)
        with torch.no_grad():
            # Decoding back into visual ink strokes [cite: 35, 10]
            decoded = model.decode(z).cpu().view(28, 28).numpy()
            digit_images.append(decoded)
    
    # Stitch digits side-by-side 
    combined = np.hstack(digit_images)
    frame = (combined * 255).astype(np.uint8)
    frames.append(frame)

# 6. Save Result [cite: 16]
os.makedirs('outputs', exist_ok=True)
filename = f"morph_{''.join(map(str, SOURCE_DIGITS))}_to_{''.join(map(str, TARGET_DIGITS))}.gif"
imageio.mimsave(f'outputs/{filename}', frames, fps=FPS, loop=0)

print(f"Success! Output saved to outputs/{filename}")