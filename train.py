import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from vae_model import VAE  # Importing your blueprint
import os

# 1. Configuration
batch_size = 128
epochs = 15
learning_rate = 1e-3
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Data Loading (The "Why": Getting the 60,000 examples)
transform = transforms.ToTensor()
train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# 3. Initialize Model and Optimizer
model = VAE().to(device)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# 4. Loss Function (The "Why": Measuring how well the Chef is learning)
def loss_function(recon_x, x, mu, logvar):
    # BCE measures how close the pixels are to the original
    BCE = torch.nn.functional.binary_cross_entropy(recon_x, x.view(-1, 784), reduction='sum')
    # KLD ensures the "Latent Space" is organized and smooth for morphing
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD

# 5. Training Loop
model.train()
for epoch in range(epochs):
    train_loss = 0
    for batch_idx, (data, _) in enumerate(train_loader):
        data = data.to(device)
        optimizer.zero_grad()
        
        recon_batch, mu, logvar = model(data)
        loss = loss_function(recon_batch, data, mu, logvar)
        
        loss.backward()
        train_loss += loss.item()
        optimizer.step()
        
    print(f"Epoch {epoch+1}: Average Loss: {train_loss / len(train_loader.dataset):.4f}")

# 6. Save the Model
os.makedirs('models', exist_ok=True)
torch.save(model.state_dict(), 'models/vae_mnist.pth')
print("Training complete! Model saved in models/vae_mnist.pth")