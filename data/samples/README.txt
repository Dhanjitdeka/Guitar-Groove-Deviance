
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
        