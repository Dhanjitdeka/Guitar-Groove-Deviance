"""
Autoencoder model for anomaly detection in guitar recordings.
Supports both PyTorch and TensorFlow backends.
"""

import numpy as np
from typing import Tuple, Optional
import os


class PyTorchAutoencoder:
    """PyTorch implementation of the autoencoder."""
    
    def __init__(self, input_dim: int, hidden_dims: list = [256, 128, 64], 
                 latent_dim: int = 32, dropout: float = 0.2):
        """
        Initialize the PyTorch autoencoder.
        
        Args:
            input_dim: Dimension of input embeddings
            hidden_dims: List of hidden layer dimensions
            latent_dim: Dimension of latent space
            dropout: Dropout rate
        """
        import torch
        import torch.nn as nn
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder
        decoder_layers = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
        
        # Move to device
        self.encoder.to(self.device)
        self.decoder.to(self.device)
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=0.001
        )
        
        # Loss function
        self.criterion = nn.MSELoss()
    
    def forward(self, x):
        """Forward pass through the autoencoder."""
        import torch
        x = x.to(self.device)
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded, encoded
    
    def train_step(self, x):
        """Single training step."""
        import torch
        self.encoder.train()
        self.decoder.train()
        
        self.optimizer.zero_grad()
        decoded, encoded = self.forward(x)
        loss = self.criterion(decoded, x)
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def predict(self, x):
        """Make predictions (reconstruction)."""
        import torch
        self.encoder.eval()
        self.decoder.eval()
        
        with torch.no_grad():
            decoded, encoded = self.forward(x)
            return decoded.cpu().numpy(), encoded.cpu().numpy()
    
    def get_reconstruction_loss(self, x):
        """Get reconstruction loss for anomaly detection."""
        import torch
        self.encoder.eval()
        self.decoder.eval()
        
        with torch.no_grad():
            decoded, _ = self.forward(x)
            loss = self.criterion(decoded, x)
            return loss.item()
    
    def save(self, path: str):
        """Save the model."""
        import torch
        torch.save({
            'encoder_state_dict': self.encoder.state_dict(),
            'decoder_state_dict': self.decoder.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'input_dim': self.input_dim,
            'latent_dim': self.latent_dim
        }, path)
    
    def load(self, path: str):
        """Load the model."""
        import torch
        checkpoint = torch.load(path, map_location=self.device)
        self.encoder.load_state_dict(checkpoint['encoder_state_dict'])
        self.decoder.load_state_dict(checkpoint['decoder_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])


class TensorFlowAutoencoder:
    """TensorFlow implementation of the autoencoder."""
    
    def __init__(self, input_dim: int, hidden_dims: list = [256, 128, 64], 
                 latent_dim: int = 32, dropout: float = 0.2):
        """
        Initialize the TensorFlow autoencoder.
        
        Args:
            input_dim: Dimension of input embeddings
            hidden_dims: List of hidden layer dimensions
            latent_dim: Dimension of latent space
            dropout: Dropout rate
        """
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Encoder
        encoder_input = keras.Input(shape=(input_dim,))
        x = encoder_input
        
        for hidden_dim in hidden_dims:
            x = layers.Dense(hidden_dim, activation='relu')(x)
            x = layers.Dropout(dropout)(x)
        
        encoded = layers.Dense(latent_dim, activation='relu')(x)
        self.encoder = keras.Model(encoder_input, encoded)
        
        # Decoder
        decoder_input = keras.Input(shape=(latent_dim,))
        x = decoder_input
        
        for hidden_dim in reversed(hidden_dims):
            x = layers.Dense(hidden_dim, activation='relu')(x)
            x = layers.Dropout(dropout)(x)
        
        decoded = layers.Dense(input_dim, activation='linear')(x)
        self.decoder = keras.Model(decoder_input, decoded)
        
        # Full autoencoder
        autoencoder_input = keras.Input(shape=(input_dim,))
        encoded = self.encoder(autoencoder_input)
        decoded = self.decoder(encoded)
        self.autoencoder = keras.Model(autoencoder_input, decoded)
        
        # Compile
        self.autoencoder.compile(optimizer='adam', loss='mse')
    
    def train(self, x_train, x_val=None, epochs=100, batch_size=32, 
              early_stopping_patience=10, verbose=1):
        """Train the autoencoder."""
        callbacks = []
        
        if x_val is not None:
            callbacks.append(
                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=early_stopping_patience,
                    restore_best_weights=True
                )
            )
        
        history = self.autoencoder.fit(
            x_train, x_train,
            validation_data=(x_val, x_val) if x_val is not None else None,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        return history
    
    def predict(self, x):
        """Make predictions (reconstruction)."""
        decoded = self.autoencoder.predict(x, verbose=0)
        encoded = self.encoder.predict(x, verbose=0)
        return decoded, encoded
    
    def get_reconstruction_loss(self, x):
        """Get reconstruction loss for anomaly detection."""
        decoded = self.autoencoder.predict(x, verbose=0)
        mse = np.mean((x - decoded) ** 2, axis=1)
        return mse
    
    def save(self, path: str):
        """Save the model."""
        self.autoencoder.save(path)
    
    def load(self, path: str):
        """Load the model."""
        import tensorflow as tf
        self.autoencoder = tf.keras.models.load_model(path)


def create_autoencoder(backend: str = 'pytorch', **kwargs):
    """
    Factory function to create an autoencoder with the specified backend.
    
    Args:
        backend: 'pytorch' or 'tensorflow'
        **kwargs: Additional arguments for the autoencoder
        
    Returns:
        Autoencoder instance
    """
    if backend.lower() == 'pytorch':
        return PyTorchAutoencoder(**kwargs)
    elif backend.lower() == 'tensorflow':
        return TensorFlowAutoencoder(**kwargs)
    else:
        raise ValueError(f"Unsupported backend: {backend}. Use 'pytorch' or 'tensorflow'.")


def main():
    """Test the autoencoder implementations."""
    # Test data
    input_dim = 38  # Based on our embedding extractor
    n_samples = 1000
    x = np.random.randn(n_samples, input_dim)
    
    print("Testing PyTorch autoencoder...")
    try:
        pytorch_ae = PyTorchAutoencoder(input_dim=input_dim)
        print(f"PyTorch autoencoder created successfully")
        print(f"Input dimension: {input_dim}")
        print(f"Latent dimension: {pytorch_ae.latent_dim}")
    except Exception as e:
        print(f"PyTorch autoencoder failed: {e}")
    
    print("\nTesting TensorFlow autoencoder...")
    try:
        tf_ae = TensorFlowAutoencoder(input_dim=input_dim)
        print(f"TensorFlow autoencoder created successfully")
        print(f"Input dimension: {input_dim}")
        print(f"Latent dimension: {tf_ae.latent_dim}")
    except Exception as e:
        print(f"TensorFlow autoencoder failed: {e}")


if __name__ == "__main__":
    main()
