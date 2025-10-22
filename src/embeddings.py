"""
Audio embedding extraction module for Guitar Groove Deviance.
Uses librosa-based feature extraction as an alternative to OpenL3.
"""

import os
import numpy as np
import librosa
import soundfile as sf
from typing import List, Tuple, Optional
import pickle
from tqdm import tqdm


class AudioEmbeddingExtractor:
    """
    Extract audio embeddings using librosa-based features as an alternative to OpenL3.
    """
    
    def __init__(self, 
                 window_size: float = 5.0,
                 hop_size: float = 2.5,
                 sr: int = 22050,
                 cache_dir: str = "data/embeddings_cache"):
        """
        Initialize the embedding extractor.
        
        Args:
            window_size: Size of audio windows in seconds
            hop_size: Hop size between windows in seconds
            sr: Sample rate for audio processing
            cache_dir: Directory to cache extracted embeddings
        """
        self.window_size = window_size
        self.hop_size = hop_size
        self.sr = sr
        self.cache_dir = cache_dir
        
        # Create cache directory if it doesn't exist
        os.makedirs(cache_dir, exist_ok=True)
        
        # Calculate samples
        self.window_samples = int(window_size * sr)
        self.hop_samples = int(hop_size * sr)
    
    def extract_features(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract comprehensive audio features using librosa.
        
        Args:
            audio: Audio signal
            
        Returns:
            Feature vector combining multiple audio features
        """
        # Mel-frequency cepstral coefficients (MFCCs)
        mfccs = librosa.feature.mfcc(y=audio, sr=self.sr, n_mfcc=13)
        
        # Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=self.sr)
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=self.sr)
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=self.sr)
        zero_crossing_rate = librosa.feature.zero_crossing_rate(audio)
        
        # Rhythm features
        tempo, beats = librosa.beat.beat_track(y=audio, sr=self.sr)
        onset_frames = librosa.onset.onset_detect(y=audio, sr=self.sr)
        
        # Chroma features (harmonic content)
        chroma = librosa.feature.chroma_stft(y=audio, sr=self.sr)
        
        # Tonnetz features (harmonic network)
        tonnetz = librosa.feature.tonnetz(y=audio, sr=self.sr)
        
        # Combine all features - ensure all are 1D arrays
        # Debug: print shapes
        mfcc_mean = np.mean(mfccs, axis=1)
        sc_mean = np.array([np.mean(spectral_centroids)])
        sr_mean = np.array([np.mean(spectral_rolloff)])
        sb_mean = np.array([np.mean(spectral_bandwidth)])
        zcr_mean = np.array([np.mean(zero_crossing_rate)])
        tempo_array = np.array([tempo]).flatten()
        beat_density = np.array([len(beats) / len(audio) * self.sr])
        onset_density = np.array([len(onset_frames) / len(audio) * self.sr])
        chroma_mean = np.mean(chroma, axis=1)
        tonnetz_mean = np.mean(tonnetz, axis=1)
        
        
        features = np.concatenate([
            mfcc_mean,  # 13 MFCCs
            sc_mean,  # 1 value
            sr_mean,  # 1 value
            sb_mean,  # 1 value
            zcr_mean,  # 1 value
            tempo_array,  # 1 value
            beat_density,  # Beat density - 1 value
            onset_density,  # Onset density - 1 value
            chroma_mean,  # 12 chroma features
            tonnetz_mean  # 6 tonnetz features
        ])
        
        return features
    
    def extract_embeddings_from_file(self, file_path: str, 
                                   use_cache: bool = True) -> Tuple[np.ndarray, List[float]]:
        """
        Extract embeddings from an audio file.
        
        Args:
            file_path: Path to audio file
            use_cache: Whether to use cached embeddings if available
            
        Returns:
            Tuple of (embeddings_array, timestamps)
        """
        # Check cache first
        cache_path = os.path.join(self.cache_dir, 
                                 f"{os.path.basename(file_path)}_embeddings.pkl")
        
        if use_cache and os.path.exists(cache_path):
            print(f"Loading cached embeddings from {cache_path}")
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        
        print(f"Extracting embeddings from {file_path}")
        
        # Load audio
        audio, sr = librosa.load(file_path, sr=self.sr)
        
        # Extract embeddings for each window
        embeddings = []
        timestamps = []
        
        for start in tqdm(range(0, len(audio) - self.window_samples + 1, self.hop_samples),
                         desc="Extracting embeddings"):
            end = start + self.window_samples
            window = audio[start:end]
            
            # Extract features for this window
            features = self.extract_features(window)
            embeddings.append(features)
            
            # Calculate timestamp
            timestamp = start / sr
            timestamps.append(timestamp)
        
        embeddings = np.array(embeddings)
        
        # Cache the results
        if use_cache:
            with open(cache_path, 'wb') as f:
                pickle.dump((embeddings, timestamps), f)
        
        return embeddings, timestamps
    
    def extract_embeddings_from_directory(self, directory: str, 
                                        file_extensions: List[str] = ['.wav', '.mp3', '.flac']) -> Tuple[np.ndarray, List[str]]:
        """
        Extract embeddings from all audio files in a directory.
        
        Args:
            directory: Directory containing audio files
            file_extensions: List of audio file extensions to process
            
        Returns:
            Tuple of (all_embeddings, file_paths)
        """
        all_embeddings = []
        file_paths = []
        
        # Find all audio files
        audio_files = []
        for ext in file_extensions:
            audio_files.extend([f for f in os.listdir(directory) if f.lower().endswith(ext)])
        
        print(f"Found {len(audio_files)} audio files in {directory}")
        
        for filename in audio_files:
            file_path = os.path.join(directory, filename)
            try:
                embeddings, _ = self.extract_embeddings_from_file(file_path)
                all_embeddings.append(embeddings)
                file_paths.append(file_path)
            except Exception as e:
                print(f"Error processing {file_path}: {e}")
                continue
        
        if all_embeddings:
            all_embeddings = np.vstack(all_embeddings)
        
        return all_embeddings, file_paths
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of the extracted embeddings.
        
        Returns:
            Embedding dimension
        """
        # Calculate based on the features we extract
        # 13 MFCCs + 1 spectral centroid + 1 spectral rolloff + 1 spectral bandwidth + 
        # 1 zero crossing rate + 1 tempo + 1 beat density + 1 onset density + 
        # 12 chroma + 6 tonnetz = 38 features
        return 38


def main():
    """Test the embedding extractor."""
    extractor = AudioEmbeddingExtractor()
    
    # Test with a sample audio file if available
    test_dir = "data"
    if os.path.exists(test_dir):
        audio_files = [f for f in os.listdir(test_dir) if f.endswith(('.wav', '.mp3', '.flac'))]
        if audio_files:
            test_file = os.path.join(test_dir, audio_files[0])
            print(f"Testing with {test_file}")
            embeddings, timestamps = extractor.extract_embeddings_from_file(test_file)
            print(f"Extracted {len(embeddings)} embeddings with dimension {embeddings.shape[1]}")
            print(f"Time range: {timestamps[0]:.2f}s to {timestamps[-1]:.2f}s")
        else:
            print("No audio files found in data directory for testing")
    else:
        print("Data directory not found")


if __name__ == "__main__":
    main()
