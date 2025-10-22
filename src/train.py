"""
Training script for the autoencoder on normal guitar recordings.
"""

import os
import numpy as np
import argparse
from typing import Optional, Tuple
import json
from datetime import datetime

from embeddings import AudioEmbeddingExtractor
from autoencoder import create_autoencoder


class AutoencoderTrainer:
    """Trainer class for the autoencoder."""
    
    def __init__(self, 
                 data_dir: str = "data/normal",
                 model_dir: str = "models",
                 backend: str = "pytorch",
                 window_size: float = 5.0,
                 hop_size: float = 2.5):
        """
        Initialize the trainer.
        
        Args:
            data_dir: Directory containing normal guitar recordings
            model_dir: Directory to save trained models
            backend: 'pytorch' or 'tensorflow'
            window_size: Size of audio windows in seconds
            hop_size: Hop size between windows in seconds
        """
        self.data_dir = data_dir
        self.model_dir = model_dir
        self.backend = backend
        self.window_size = window_size
        self.hop_size = hop_size
        
        # Create directories
        os.makedirs(model_dir, exist_ok=True)
        
        # Initialize components
        self.extractor = AudioEmbeddingExtractor(
            window_size=window_size,
            hop_size=hop_size
        )
        
        # Will be initialized after we know the embedding dimension
        self.autoencoder = None
        self.training_history = {}
    
    def load_training_data(self) -> Tuple[np.ndarray, list]:
        """
        Load and extract embeddings from normal recordings.
        
        Returns:
            Tuple of (embeddings, file_paths)
        """
        print(f"Loading training data from {self.data_dir}")
        
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"Training data directory not found: {self.data_dir}")
        
        # Extract embeddings from all files in the directory
        embeddings, file_paths = self.extractor.extract_embeddings_from_directory(self.data_dir)
        
        if len(embeddings) == 0:
            raise ValueError("No embeddings extracted. Check if audio files exist in the data directory.")
        
        print(f"Extracted {len(embeddings)} embeddings from {len(file_paths)} files")
        print(f"Embedding dimension: {embeddings.shape[1]}")
        
        return embeddings, file_paths
    
    def train(self, 
              epochs: int = 100,
              batch_size: int = 32,
              validation_split: float = 0.2,
              early_stopping_patience: int = 10,
              learning_rate: float = 0.001,
              hidden_dims: list = [256, 128, 64],
              latent_dim: int = 32,
              dropout: float = 0.2) -> dict:
        """
        Train the autoencoder.
        
        Args:
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Fraction of data to use for validation
            early_stopping_patience: Patience for early stopping
            learning_rate: Learning rate for optimizer
            hidden_dims: Hidden layer dimensions
            latent_dim: Latent space dimension
            dropout: Dropout rate
            
        Returns:
            Training history dictionary
        """
        print("Starting autoencoder training...")
        
        # Load training data
        embeddings, file_paths = self.load_training_data()
        
        # Initialize autoencoder
        self.autoencoder = create_autoencoder(
            backend=self.backend,
            input_dim=embeddings.shape[1],
            hidden_dims=hidden_dims,
            latent_dim=latent_dim,
            dropout=dropout
        )
        
        print(f"Created {self.backend} autoencoder with input_dim={embeddings.shape[1]}, latent_dim={latent_dim}")
        
        # Split data for validation
        n_val = int(len(embeddings) * validation_split)
        indices = np.random.permutation(len(embeddings))
        train_indices = indices[n_val:]
        val_indices = indices[:n_val]
        
        x_train = embeddings[train_indices]
        x_val = embeddings[val_indices] if n_val > 0 else None
        
        print(f"Training samples: {len(x_train)}")
        if x_val is not None:
            print(f"Validation samples: {len(x_val)}")
        
        # Train the model
        if self.backend == 'pytorch':
            self.training_history = self._train_pytorch(
                x_train, x_val, epochs, batch_size, early_stopping_patience, learning_rate
            )
        else:  # tensorflow
            self.training_history = self._train_tensorflow(
                x_train, x_val, epochs, batch_size, early_stopping_patience
            )
        
        # Calculate reconstruction loss statistics for anomaly detection
        self._calculate_thresholds(x_train)
        
        # Save the trained model
        model_path = os.path.join(self.model_dir, f"autoencoder_{self.backend}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pth" if self.backend == 'pytorch' else f"autoencoder_{self.backend}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.h5")
        self.autoencoder.save(model_path)
        
        # Save training metadata
        metadata = {
            'model_path': model_path,
            'backend': self.backend,
            'input_dim': embeddings.shape[1],
            'latent_dim': latent_dim,
            'hidden_dims': hidden_dims,
            'dropout': dropout,
            'window_size': self.window_size,
            'hop_size': self.hop_size,
            'training_samples': len(x_train),
            'validation_samples': len(x_val) if x_val is not None else 0,
            'epochs_trained': len(self.training_history.get('train_loss', [])),
            'final_train_loss': self.training_history.get('train_loss', [])[-1] if self.training_history.get('train_loss') else None,
            'final_val_loss': self.training_history.get('val_loss', [])[-1] if self.training_history.get('val_loss') else None,
            'anomaly_threshold': getattr(self, 'anomaly_threshold', None),
            'training_date': datetime.now().isoformat()
        }
        
        metadata_path = os.path.join(self.model_dir, f"training_metadata_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Model saved to {model_path}")
        print(f"Metadata saved to {metadata_path}")
        
        return self.training_history
    
    def _train_pytorch(self, x_train, x_val, epochs, batch_size, early_stopping_patience, learning_rate):
        """Train PyTorch autoencoder."""
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        
        # Convert to tensors
        x_train_tensor = torch.FloatTensor(x_train)
        x_val_tensor = torch.FloatTensor(x_val) if x_val is not None else None
        
        # Create data loaders
        train_dataset = TensorDataset(x_train_tensor, x_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        val_loader = None
        if x_val_tensor is not None:
            val_dataset = TensorDataset(x_val_tensor, x_val_tensor)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Training loop
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training
            self.autoencoder.encoder.train()
            self.autoencoder.decoder.train()
            epoch_train_loss = 0
            
            for batch_x, batch_y in train_loader:
                loss = self.autoencoder.train_step(batch_x)
                epoch_train_loss += loss
            
            epoch_train_loss /= len(train_loader)
            train_losses.append(epoch_train_loss)
            
            # Validation
            if val_loader is not None:
                self.autoencoder.encoder.eval()
                self.autoencoder.decoder.eval()
                epoch_val_loss = 0
                
                with torch.no_grad():
                    for batch_x, batch_y in val_loader:
                        loss = self.autoencoder.get_reconstruction_loss(batch_x)
                        epoch_val_loss += loss
                
                epoch_val_loss /= len(val_loader)
                val_losses.append(epoch_val_loss)
                
                # Early stopping
                if epoch_val_loss < best_val_loss:
                    best_val_loss = epoch_val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
                
                print(f"Epoch {epoch+1}/{epochs}: train_loss={epoch_train_loss:.6f}, val_loss={epoch_val_loss:.6f}")
            else:
                print(f"Epoch {epoch+1}/{epochs}: train_loss={epoch_train_loss:.6f}")
        
        return {
            'train_loss': train_losses,
            'val_loss': val_losses if val_losses else None
        }
    
    def _train_tensorflow(self, x_train, x_val, epochs, batch_size, early_stopping_patience):
        """Train TensorFlow autoencoder."""
        return self.autoencoder.train(
            x_train, x_val, epochs, batch_size, early_stopping_patience
        ).history
    
    def _calculate_thresholds(self, x_train):
        """Calculate anomaly detection thresholds."""
        print("Calculating anomaly detection thresholds...")
        
        # Get reconstruction losses for training data
        if self.backend == 'pytorch':
            import torch
            with torch.no_grad():
                x_tensor = torch.FloatTensor(x_train)
                losses = []
                for i in range(0, len(x_tensor), 1000):  # Process in batches
                    batch = x_tensor[i:i+1000]
                    batch_losses = []
                    for j in range(len(batch)):
                        loss = self.autoencoder.get_reconstruction_loss(batch[j:j+1])
                        batch_losses.append(loss)
                    losses.extend(batch_losses)
        else:  # tensorflow
            losses = self.autoencoder.get_reconstruction_loss(x_train)
        
        # Calculate threshold (95th percentile)
        self.anomaly_threshold = np.percentile(losses, 95)
        self.mean_loss = np.mean(losses)
        self.std_loss = np.std(losses)
        
        print(f"Anomaly threshold (95th percentile): {self.anomaly_threshold:.6f}")
        print(f"Mean reconstruction loss: {self.mean_loss:.6f}")
        print(f"Std reconstruction loss: {self.std_loss:.6f}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train autoencoder for guitar anomaly detection')
    parser.add_argument('--data_dir', type=str, default='data/normal',
                       help='Directory containing normal guitar recordings')
    parser.add_argument('--model_dir', type=str, default='models',
                       help='Directory to save trained models')
    parser.add_argument('--backend', type=str, default='pytorch', choices=['pytorch', 'tensorflow'],
                       help='Deep learning backend')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--latent_dim', type=int, default=32,
                       help='Latent space dimension')
    parser.add_argument('--window_size', type=float, default=5.0,
                       help='Audio window size in seconds')
    parser.add_argument('--hop_size', type=float, default=2.5,
                       help='Hop size between windows in seconds')
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = AutoencoderTrainer(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        backend=args.backend,
        window_size=args.window_size,
        hop_size=args.hop_size
    )
    
    # Train the model
    history = trainer.train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        latent_dim=args.latent_dim
    )
    
    print("Training completed successfully!")


if __name__ == "__main__":
    main()
