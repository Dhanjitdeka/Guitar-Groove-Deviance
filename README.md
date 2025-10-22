# 🎸 Guitar Groove Deviance - Anomaly Detection System

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)](https://tensorflow.org/)

A machine learning system that detects anomalies in guitar recordings by identifying moments when your rhythm or tone deviates from your usual playing style.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Examples](#usage-examples)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Configuration Options](#configuration-options)
- [Output Files](#output-files)
- [Interpreting Results](#interpreting-results)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## Overview

This system uses audio embeddings and autoencoder neural networks to:
- Extract features from 5-second windows of guitar recordings
- Train an autoencoder on your "normal" playing style
- Detect high reconstruction loss → "anomaly riffs"
- Visualize anomalies with spectrograms and loss plots

## Features

- **Audio Feature Extraction**: Uses librosa-based features as an alternative to OpenL3
- **Flexible Backend**: Supports both PyTorch and TensorFlow
- **Comprehensive Visualization**: Reconstruction loss plots, spectrograms, and HTML reports
- **CLI Interface**: Easy-to-use command-line interface
- **Caching**: Efficient embedding extraction with disk caching

## Installation

1. **Clone or download this repository**
2. **Create and activate a virtual environment**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

### 1. Setup Sample Data
```bash
python main.py download-samples
```

### 2. Prepare Your Data
- **Training Data**: Place your normal guitar recordings in `data/normal/`
- **Test Data**: Place recordings to analyze in `data/test/`

### 3. Train the Model
```bash
python main.py train --data_dir data/normal --epochs 50
```

### 4. Detect Anomalies
```bash
# Single file
python main.py detect --model_path models/autoencoder_pytorch_YYYYMMDD_HHMMSS.pth --input test_recording.wav --visualize

# Directory of files
python main.py detect --model_path models/autoencoder_pytorch_YYYYMMDD_HHMMSS.pth --input data/test --output results.json
```

## Usage Examples

### Training with Custom Parameters
```bash
python main.py train \
    --data_dir data/normal \
    --backend pytorch \
    --epochs 100 \
    --batch_size 64 \
    --latent_dim 64 \
    --hidden_dims 512 256 128
```

### Detection with Custom Threshold
```bash
python main.py detect \
    --model_path models/autoencoder_pytorch_20240101_120000.pth \
    --input data/test \
    --threshold 0.15 \
    --visualize \
    --output results.json
```

## Project Structure

```
guitar-groove-deviance/
├── main.py                 # CLI entry point
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── src/                   # Source code modules
│   ├── embeddings.py      # Audio feature extraction
│   ├── autoencoder.py     # Neural network models
│   ├── train.py          # Training pipeline
│   ├── detect.py         # Anomaly detection
│   └── visualize.py      # Visualization utilities
├── data/                  # Audio data directories
│   ├── normal/           # Normal recordings for training
│   ├── test/            # Test recordings for detection
│   └── samples/         # Sample data setup
├── models/               # Trained model files
├── output/              # Generated visualizations and reports
└── venv/                # Virtual environment
```

## How It Works

### 1. Feature Extraction
- Segments audio into 5-second windows with 2.5-second overlap
- Extracts comprehensive audio features using librosa:
  - MFCCs (Mel-frequency cepstral coefficients)
  - Spectral features (centroid, rolloff, bandwidth)
  - Rhythm features (tempo, beat density, onset density)
  - Harmonic features (chroma, tonnetz)

### 2. Autoencoder Training
- Trains an autoencoder on normal playing embeddings
- Encoder compresses features to lower-dimensional latent space
- Decoder reconstructs original features
- Calculates reconstruction loss threshold (95th percentile)

### 3. Anomaly Detection
- Processes test recordings through the same feature extraction
- Calculates reconstruction loss for each window
- Flags windows with loss above threshold as anomalies
- Provides severity scores and timestamps

### 4. Visualization
- Reconstruction loss plots over time
- Spectrograms with highlighted anomaly regions
- Summary statistics for multiple files
- Interactive HTML reports

## Configuration Options

### Training Parameters
- `--epochs`: Number of training epochs (default: 100)
- `--batch_size`: Batch size for training (default: 32)
- `--latent_dim`: Latent space dimension (default: 32)
- `--hidden_dims`: Hidden layer dimensions (default: [256, 128, 64])
- `--dropout`: Dropout rate (default: 0.2)
- `--window_size`: Audio window size in seconds (default: 5.0)
- `--hop_size`: Hop size between windows in seconds (default: 2.5)

### Detection Parameters
- `--threshold`: Custom anomaly threshold (overrides model threshold)
- `--visualize`: Generate visualization plots
- `--output`: Save results to JSON file

### Backend Options
- `pytorch`: PyTorch backend (default)
- `tensorflow`: TensorFlow backend

## Output Files

### Model Files
- `autoencoder_pytorch_YYYYMMDD_HHMMSS.pth`: Trained PyTorch model
- `autoencoder_tensorflow_YYYYMMDD_HHMMSS.h5`: Trained TensorFlow model
- `training_metadata_YYYYMMDD_HHMMSS.json`: Training configuration and statistics

### Detection Results
- `results.json`: Detailed anomaly detection results
- `reconstruction_loss_YYYYMMDD_HHMMSS.png`: Loss plot
- `spectrogram_anomalies_YYYYMMDD_HHMMSS.png`: Spectrogram with anomalies
- `summary_statistics_YYYYMMDD_HHMMSS.png`: Summary plots
- `anomaly_report_YYYYMMDD_HHMMSS.html`: Interactive HTML report

## Interpreting Results

### Anomaly Detection
- **Reconstruction Loss**: Higher values indicate greater deviation from normal playing
- **Severity Score**: Ratio of loss to threshold (values > 1.0 are anomalies)
- **Anomaly Rate**: Percentage of windows flagged as anomalous

### Visualization
- **Red regions** in spectrograms indicate anomaly windows
- **Peaks** in reconstruction loss plots show anomalous moments
- **Summary statistics** provide overview of detection results

## Troubleshooting

### Common Issues

1. **No audio files found**
   - Ensure audio files are in the correct directory
   - Check file extensions (.wav, .mp3, .flac)

2. **Model loading errors**
   - Verify model file path is correct
   - Check that metadata file exists and is valid

3. **Memory issues**
   - Reduce batch size during training
   - Use smaller window sizes for large files

4. **Poor anomaly detection**
   - Ensure training data represents your normal playing style
   - Try adjusting the anomaly threshold
   - Increase training epochs or model complexity

### Performance Tips

- Use GPU acceleration for faster training (PyTorch with CUDA)
- Cache embeddings to avoid re-computation
- Use appropriate window sizes for your music style
- Ensure sufficient training data (at least 10-20 minutes of normal playing)

## Contributing

This is a research/educational project. Feel free to:
- Report issues and bugs
- Suggest improvements
- Add new features
- Improve documentation

## License

This project is open source. Use it for your own guitar practice and research!

## Acknowledgments

- Built with librosa for audio processing
- Uses PyTorch and TensorFlow for deep learning
- Inspired by OpenL3 and CLMR embedding approaches
- Designed for guitarists who want to analyze their playing patterns
