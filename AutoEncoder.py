from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class ConvAutoencoder(nn.Module):
    def __init__(self, latent_dim=32):
        super(ConvAutoencoder, self).__init__()
        
        # Encoder: Input (3, 144, 144)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),   # (3,144,144) -> (32,72,72)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # (32,72,72) -> (64,36,36)
            nn.ReLU(),
            nn.Conv2d(64, latent_dim, kernel_size=3, stride=2, padding=1),  # (64,36,36) -> (latent_dim,18,18)
            nn.ReLU()
        )
        
        # Decoder: Input (latent_dim, 18, 18)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 64, kernel_size=3, stride=2, padding=1, output_padding=1),  # -> (64,36,36)
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),           # -> (32,72,72)
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2, padding=1, output_padding=1),            # -> (3,144,144)
            nn.Sigmoid()
        )
        
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded, encoded
    

def train_autoencoder(dataset, num_epochs=20, batch_size=16, lr=0.001, latent_dim=32):
    """
    Train a convolutional autoencoder on 144x144 RGB patches.

    Parameters:
        dataset: Dataset yielding (16, 3, 144, 144) per image.
        num_epochs (int): Number of training epochs.
        batch_size (int): Batch size.
        lr (float): Learning rate.
        latent_dim (int): Dimensionality of the latent space.

    Returns:
        model: Trained ConvAutoencoder instance.
    """
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    model = ConvAutoencoder(latent_dim=latent_dim).cuda()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(num_epochs):
        total_loss = 0
        for batch in dataloader:
            batch = batch.view(-1, 3, 144, 144).cuda()  # Reshape (B, 16, 3, 144, 144) -> (B*16, 3, 144, 144)
            optimizer.zero_grad()
            reconstructed, _ = model(batch)
            loss = criterion(reconstructed, batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss/len(dataloader):.4f}")

    print("Training complete!")
    return model


def extract_features(model, dataset):
    """
    Extract flattened latent features from a trained autoencoder for 144x144 RGB patches.

    Parameters:
        model: Trained ConvAutoencoder.
        dataset: Dataset yielding (16, 3, 144, 144) tensors.

    Returns:
        np.ndarray: Flattened latent features per image (shape: N_images x latent_dim * H * W)
    """
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    features = []

    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.view(-1, 3, 144, 144).cuda()  # Shape: (16, 3, 144, 144)
            _, encoded = model(batch)  # Shape: (16, latent_dim, 18, 18)
            features.append(encoded.cpu().numpy().reshape(-1))  # Flatten

    return np.array(features)


def extract_features_spatial(model, dataset):
    """
    Extract non-flattened latent features from a trained autoencoder.

    Parameters:
        model: Trained ConvAutoencoder.
        dataset: Dataset yielding (16, 3, 144, 144) tensors.

    Returns:
        List[np.ndarray]: List of encoded tensors of shape (16, latent_dim, 18, 18)
                          One element per original image in the dataset.
    """
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    features = []

    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.view(-1, 3, 144, 144).cuda()  # Shape: (16, 3, 144, 144)
            _, encoded = model(batch)  # (16, latent_dim, 18, 18)
            features.append(encoded.cpu().numpy())  # Keep spatial structure

    return features
