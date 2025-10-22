"""
Anomaly detection script for guitar recordings.
"""

import os
import numpy as np
import argparse
import json
from typing import List, Tuple, Dict
from datetime import datetime

from embeddings import AudioEmbeddingExtractor
from autoencoder import create_autoencoder


class AnomalyDetector:
    """Anomaly detector for guitar recordings."""
    
    def __init__(self, 
                 model_path: str,
                 metadata_path: str = None,
                 window_size: float = 5.0,
                 hop_size: float = 2.5):
        """
        Initialize the anomaly detector.
        
        Args:
            model_path: Path to trained autoencoder model
            metadata_path: Path to training metadata JSON file
            window_size: Size of audio windows in seconds
            hop_size: Hop size between windows in seconds
        """
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.window_size = window_size
        self.hop_size = hop_size
        
        # Load metadata if available
        self.metadata = {}
        if metadata_path and os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
            
            # Use metadata values if available
            self.window_size = self.metadata.get('window_size', window_size)
            self.hop_size = self.metadata.get('hop_size', hop_size)
        
        # Initialize components
        self.extractor = AudioEmbeddingExtractor(
            window_size=self.window_size,
            hop_size=self.hop_size
        )
        
        # Load the trained model
        self.autoencoder = None
        self.anomaly_threshold = None
        self._load_model()
    
    def _load_model(self):
        """Load the trained autoencoder model."""
        print(f"Loading model from {self.model_path}")
        
        # Get backend from metadata or infer from file extension
        backend = self.metadata.get('backend', 'pytorch')
        if self.model_path.endswith('.h5'):
            backend = 'tensorflow'
        elif self.model_path.endswith('.pth'):
            backend = 'pytorch'
        
        # Get model parameters from metadata
        input_dim = self.metadata.get('input_dim', 38)  # Default to our embedding dimension
        latent_dim = self.metadata.get('latent_dim', 32)
        hidden_dims = self.metadata.get('hidden_dims', [256, 128, 64])
        dropout = self.metadata.get('dropout', 0.2)
        
        # Create and load the model
        self.autoencoder = create_autoencoder(
            backend=backend,
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            latent_dim=latent_dim,
            dropout=dropout
        )
        
        self.autoencoder.load(self.model_path)
        
        # Load anomaly threshold
        self.anomaly_threshold = self.metadata.get('anomaly_threshold')
        if self.anomaly_threshold is None:
            print("Warning: No anomaly threshold found in metadata. Using default threshold.")
            self.anomaly_threshold = 0.1  # Default threshold
    
    def detect_anomalies_in_file(self, file_path: str) -> Dict:
        """
        Detect anomalies in a single audio file.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Dictionary containing anomaly detection results
        """
        print(f"Detecting anomalies in {file_path}")
        
        # Extract embeddings
        embeddings, timestamps = self.extractor.extract_embeddings_from_file(file_path)
        
        if len(embeddings) == 0:
            return {
                'file_path': file_path,
                'anomalies': [],
                'total_windows': 0,
                'anomaly_count': 0,
                'anomaly_rate': 0.0
            }
        
        # Get reconstruction losses
        if self.autoencoder.backend == 'pytorch':
            import torch
            with torch.no_grad():
                x_tensor = torch.FloatTensor(embeddings)
                losses = []
                for i in range(len(x_tensor)):
                    loss = self.autoencoder.get_reconstruction_loss(x_tensor[i:i+1])
                    losses.append(loss)
        else:  # tensorflow
            losses = self.autoencoder.get_reconstruction_loss(embeddings)
        
        # Find anomalies
        anomalies = []
        for i, (loss, timestamp) in enumerate(zip(losses, timestamps)):
            if loss > self.anomaly_threshold:
                anomalies.append({
                    'window_index': i,
                    'timestamp': timestamp,
                    'reconstruction_loss': float(loss),
                    'severity': float((loss - self.anomaly_threshold) / self.anomaly_threshold)
                })
        
        return {
            'file_path': file_path,
            'anomalies': anomalies,
            'total_windows': len(embeddings),
            'anomaly_count': len(anomalies),
            'anomaly_rate': len(anomalies) / len(embeddings) if len(embeddings) > 0 else 0.0,
            'mean_reconstruction_loss': float(np.mean(losses)),
            'max_reconstruction_loss': float(np.max(losses)),
            'threshold': self.anomaly_threshold
        }
    
    def detect_anomalies_in_directory(self, directory: str, 
                                    file_extensions: List[str] = ['.wav', '.mp3', '.flac']) -> Dict:
        """
        Detect anomalies in all audio files in a directory.
        
        Args:
            directory: Directory containing audio files
            file_extensions: List of audio file extensions to process
            
        Returns:
            Dictionary containing anomaly detection results for all files
        """
        print(f"Detecting anomalies in directory {directory}")
        
        # Find all audio files
        audio_files = []
        for ext in file_extensions:
            audio_files.extend([f for f in os.listdir(directory) if f.lower().endswith(ext)])
        
        if not audio_files:
            print(f"No audio files found in {directory}")
            return {'files': [], 'summary': {}}
        
        print(f"Found {len(audio_files)} audio files")
        
        # Process each file
        results = []
        for filename in audio_files:
            file_path = os.path.join(directory, filename)
            try:
                result = self.detect_anomalies_in_file(file_path)
                results.append(result)
            except Exception as e:
                print(f"Error processing {file_path}: {e}")
                results.append({
                    'file_path': file_path,
                    'error': str(e),
                    'anomalies': [],
                    'total_windows': 0,
                    'anomaly_count': 0,
                    'anomaly_rate': 0.0
                })
        
        # Calculate summary statistics
        total_windows = sum(r.get('total_windows', 0) for r in results)
        total_anomalies = sum(r.get('anomaly_count', 0) for r in results)
        files_with_anomalies = sum(1 for r in results if r.get('anomaly_count', 0) > 0)
        
        summary = {
            'total_files': len(results),
            'files_with_anomalies': files_with_anomalies,
            'total_windows': total_windows,
            'total_anomalies': total_anomalies,
            'overall_anomaly_rate': total_anomalies / total_windows if total_windows > 0 else 0.0,
            'detection_date': datetime.now().isoformat()
        }
        
        return {
            'files': results,
            'summary': summary
        }
    
    def save_results(self, results: Dict, output_path: str):
        """Save detection results to JSON file."""
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {output_path}")


def main():
    """Main detection function."""
    parser = argparse.ArgumentParser(description='Detect anomalies in guitar recordings')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained autoencoder model')
    parser.add_argument('--metadata_path', type=str, default=None,
                       help='Path to training metadata JSON file')
    parser.add_argument('--input', type=str, required=True,
                       help='Path to audio file or directory to analyze')
    parser.add_argument('--output', type=str, default=None,
                       help='Path to save results JSON file')
    parser.add_argument('--threshold', type=float, default=None,
                       help='Custom anomaly threshold (overrides model threshold)')
    
    args = parser.parse_args()
    
    # Create detector
    detector = AnomalyDetector(
        model_path=args.model_path,
        metadata_path=args.metadata_path
    )
    
    # Override threshold if provided
    if args.threshold is not None:
        detector.anomaly_threshold = args.threshold
        print(f"Using custom threshold: {args.threshold}")
    
    # Detect anomalies
    if os.path.isfile(args.input):
        # Single file
        results = detector.detect_anomalies_in_file(args.input)
        print(f"\nDetection Results for {args.input}:")
        print(f"Total windows: {results['total_windows']}")
        print(f"Anomalies found: {results['anomaly_count']}")
        print(f"Anomaly rate: {results['anomaly_rate']:.2%}")
        print(f"Mean reconstruction loss: {results.get('mean_reconstruction_loss', 0):.6f}")
        
        if results['anomalies']:
            print("\nAnomaly details:")
            for anomaly in results['anomalies']:
                print(f"  Time: {anomaly['timestamp']:.2f}s, Loss: {anomaly['reconstruction_loss']:.6f}, Severity: {anomaly['severity']:.2f}")
    
    elif os.path.isdir(args.input):
        # Directory
        results = detector.detect_anomalies_in_directory(args.input)
        print(f"\nDetection Results for {args.input}:")
        print(f"Total files: {results['summary']['total_files']}")
        print(f"Files with anomalies: {results['summary']['files_with_anomalies']}")
        print(f"Total windows: {results['summary']['total_windows']}")
        print(f"Total anomalies: {results['summary']['total_anomalies']}")
        print(f"Overall anomaly rate: {results['summary']['overall_anomaly_rate']:.2%}")
        
        # Show files with anomalies
        files_with_anomalies = [f for f in results['files'] if f.get('anomaly_count', 0) > 0]
        if files_with_anomalies:
            print(f"\nFiles with anomalies:")
            for file_result in files_with_anomalies:
                print(f"  {os.path.basename(file_result['file_path'])}: {file_result['anomaly_count']} anomalies ({file_result['anomaly_rate']:.2%})")
    
    else:
        print(f"Error: {args.input} is not a valid file or directory")
        return
    
    # Save results if output path provided
    if args.output:
        detector.save_results(results, args.output)


if __name__ == "__main__":
    main()
