"""
Main CLI interface for Guitar Groove Deviance anomaly detection system.
"""

import os
import sys
import argparse
import json
from datetime import datetime
from typing import Optional

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from embeddings import AudioEmbeddingExtractor
from autoencoder import create_autoencoder
from train import AutoencoderTrainer
from detect import AnomalyDetector
from visualize import AnomalyVisualizer


def download_sample_data(output_dir: str = "data/samples"):
    """
    Download or generate sample guitar recordings for testing.
    
    Args:
        output_dir: Directory to save sample data
    """
    print("Setting up sample data...")
    os.makedirs(output_dir, exist_ok=True)
    
    # For now, create a simple instruction file
    # In a real implementation, this would download actual guitar samples
    instruction_file = os.path.join(output_dir, "README.txt")
    with open(instruction_file, 'w') as f:
        f.write("""
Sample Data Setup Instructions
==============================

To use this anomaly detection system, you need to provide your own guitar recordings.

Directory Structure:
- data/normal/     - Place your normal guitar recordings here for training
- data/test/       - Place test recordings here for anomaly detection
- data/samples/    - This directory (for sample data)

For training:
1. Record several minutes of your normal guitar playing style
2. Save the recordings as WAV, MP3, or FLAC files
3. Place them in the data/normal/ directory
4. Run: python main.py train

For detection:
1. Record or use guitar recordings you want to analyze
2. Place them in the data/test/ directory
3. Run: python main.py detect --model_path models/autoencoder_pytorch_YYYYMMDD_HHMMSS.pth

Supported audio formats: WAV, MP3, FLAC
Recommended: 44.1kHz sample rate, mono or stereo
        """)
    
    print(f"Sample data instructions created in {instruction_file}")
    print("Please add your own guitar recordings to the appropriate directories.")


def train_model(args):
    """Train the autoencoder model."""
    print("Starting model training...")
    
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
        latent_dim=args.latent_dim,
        hidden_dims=args.hidden_dims,
        dropout=args.dropout
    )
    
    print("Training completed successfully!")
    print(f"Model saved in {args.model_dir}")
    
    # Print training summary
    if 'train_loss' in history:
        final_loss = history['train_loss'][-1]
        print(f"Final training loss: {final_loss:.6f}")
    
    if 'val_loss' in history and history['val_loss']:
        final_val_loss = history['val_loss'][-1]
        print(f"Final validation loss: {final_val_loss:.6f}")


def detect_anomalies(args):
    """Detect anomalies in audio files."""
    print("Starting anomaly detection...")
    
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
        print(f"Results saved to {args.output}")
    
    # Generate visualizations if requested
    if args.visualize:
        print("Generating visualizations...")
        visualizer = AnomalyVisualizer()
        
        if 'anomalies' in results:  # Single file
            loss_plot = visualizer.plot_reconstruction_loss(results, args.input)
            print(f"Reconstruction loss plot: {loss_plot}")
            
            if os.path.exists(args.input):
                spec_plot = visualizer.plot_spectrogram_with_anomalies(args.input, results)
                print(f"Spectrogram plot: {spec_plot}")
        else:  # Multiple files
            summary_plot = visualizer.plot_summary_statistics(results)
            print(f"Summary statistics plot: {summary_plot}")
        
        # Create HTML report
        report_path = visualizer.create_anomaly_report(results)
        print(f"HTML report: {report_path}")


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description='Guitar Groove Deviance - Anomaly Detection System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download sample data
  python main.py download-samples
  
  # Train on normal recordings
  python main.py train --data_dir data/normal --epochs 50
  
  # Detect anomalies in a single file
  python main.py detect --model_path models/autoencoder_pytorch_20240101_120000.pth --input test_recording.wav --visualize
  
  # Detect anomalies in a directory
  python main.py detect --model_path models/autoencoder_pytorch_20240101_120000.pth --input data/test --output results.json
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Download samples command
    download_parser = subparsers.add_parser('download-samples', help='Download or setup sample data')
    download_parser.add_argument('--output_dir', type=str, default='data/samples',
                               help='Directory to save sample data')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train the autoencoder model')
    train_parser.add_argument('--data_dir', type=str, default='data/normal',
                            help='Directory containing normal guitar recordings')
    train_parser.add_argument('--model_dir', type=str, default='models',
                            help='Directory to save trained models')
    train_parser.add_argument('--backend', type=str, default='pytorch', choices=['pytorch', 'tensorflow'],
                            help='Deep learning backend')
    train_parser.add_argument('--epochs', type=int, default=100,
                            help='Number of training epochs')
    train_parser.add_argument('--batch_size', type=int, default=32,
                            help='Batch size for training')
    train_parser.add_argument('--latent_dim', type=int, default=32,
                            help='Latent space dimension')
    train_parser.add_argument('--hidden_dims', type=int, nargs='+', default=[256, 128, 64],
                            help='Hidden layer dimensions')
    train_parser.add_argument('--dropout', type=float, default=0.2,
                            help='Dropout rate')
    train_parser.add_argument('--window_size', type=float, default=5.0,
                            help='Audio window size in seconds')
    train_parser.add_argument('--hop_size', type=float, default=2.5,
                            help='Hop size between windows in seconds')
    
    # Detect command
    detect_parser = subparsers.add_parser('detect', help='Detect anomalies in audio files')
    detect_parser.add_argument('--model_path', type=str, required=True,
                             help='Path to trained autoencoder model')
    detect_parser.add_argument('--metadata_path', type=str, default=None,
                             help='Path to training metadata JSON file')
    detect_parser.add_argument('--input', type=str, required=True,
                             help='Path to audio file or directory to analyze')
    detect_parser.add_argument('--output', type=str, default=None,
                             help='Path to save results JSON file')
    detect_parser.add_argument('--threshold', type=float, default=None,
                             help='Custom anomaly threshold (overrides model threshold)')
    detect_parser.add_argument('--visualize', action='store_true',
                             help='Generate visualization plots')
    
    # Parse arguments
    args = parser.parse_args()
    
    if args.command == 'download-samples':
        download_sample_data(args.output_dir)
    
    elif args.command == 'train':
        train_model(args)
    
    elif args.command == 'detect':
        detect_anomalies(args)
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
