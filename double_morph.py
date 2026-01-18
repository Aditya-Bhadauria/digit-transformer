import torch
import numpy as np
import imageio
import random
from vae_model import VAE
from torchvision import datasets, transforms
import os

# 1. Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = VAE().to(device)
model.load_state_dict(torch.load('models/vae_mnist.pth'))
model.eval()

# 2. Get Data
transform = transforms.ToTensor()
test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)

def get_digit_img(target_label):
    """Helper to find a specific digit in the dataset"""
    for img, label in test_dataset:
        if label == target_label:
            return img
    return test_dataset[0][0]

# --- CONFIGURATION ---
# Example: Morphing "23" to "56"
source_digits = [1, 0]
target_digits = [6, 9]
# ---------------------

# 3. Encoding all four digits
with torch.no_grad():
    # Tens place
    mu_s1, _ = model.encode(get_digit_img(source_digits[0]).view(-1, 784).to(device))
    mu_t1, _ = model.encode(get_digit_img(target_digits[0]).view(-1, 784).to(device))
    # Units place
    mu_s2, _ = model.encode(get_digit_img(source_digits[1]).view(-1, 784).to(device))
    mu_t2, _ = model.encode(get_digit_img(target_digits[1]).view(-1, 784).to(device))

# 4. Interpolation & Stitching
steps = 40
ratios = np.linspace(0, 1, steps)
ratios = np.concatenate([ratios, ratios[::-1]]) # Loop it
frames = []

print(f"Morphing {source_digits} to {target_digits}...")

for alpha in ratios:
    # Calculate latent points for both positions
    z1 = mu_s1 + alpha * (mu_t1 - mu_s1)
    z2 = mu_s2 + alpha * (mu_t2 - mu_s2)
    
    with torch.no_grad():
        # Decode both digits
        digit1 = model.decode(z1).cpu().view(28, 28).numpy()
        digit2 = model.decode(z2).cpu().view(28, 28).numpy()
        
        # Stitch them side-by-side (Horizontal Stack)
        combined = np.hstack((digit1, digit2))
        
        # Convert to 0-255 format
        frame = (combined * 255).astype(np.uint8)
        frames.append(frame)

# 5. Save GIF
os.makedirs('outputs', exist_ok=True)
output_name = f"morph_{''.join(map(str, source_digits))}_to_{''.join(map(str, target_digits))}.gif"
imageio.mimsave(f'outputs/{output_name}', frames, fps=20, loop=0)

print(f"Success! Double-digit morph saved in outputs/{output_name}")