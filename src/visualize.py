"""
Visualization utilities for anomaly detection results.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import librosa.display
from typing import Dict, List, Optional
import json
from datetime import datetime


class AnomalyVisualizer:
    """Visualizer for anomaly detection results."""
    
    def __init__(self, output_dir: str = "output"):
        """
        Initialize the visualizer.
        
        Args:
            output_dir: Directory to save visualization outputs
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def plot_reconstruction_loss(self, 
                               results: Dict, 
                               file_path: str = None,
                               save_path: str = None) -> str:
        """
        Plot reconstruction loss over time for a single file.
        
        Args:
            results: Detection results dictionary
            file_path: Path to audio file (for waveform overlay)
            save_path: Path to save the plot
            
        Returns:
            Path to saved plot
        """
        if 'anomalies' not in results:
            raise ValueError("Results must contain 'anomalies' key for single file visualization")
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # Calculate timestamps and losses for all windows
        total_windows = results['total_windows']
        timestamps = np.linspace(0, total_windows * 2.5, total_windows)  # Assuming 2.5s hop
        
        # Create loss array
        losses = np.zeros(total_windows)
        for anomaly in results['anomalies']:
            idx = anomaly['window_index']
            losses[idx] = anomaly['reconstruction_loss']
        
        # Fill in non-anomaly losses (approximate)
        mean_loss = results.get('mean_reconstruction_loss', 0)
        threshold = results.get('threshold', 0.1)
        losses[losses == 0] = mean_loss * 0.8  # Approximate normal losses
        
        # Plot reconstruction loss
        axes[0].plot(timestamps, losses, 'b-', alpha=0.7, label='Reconstruction Loss')
        axes[0].axhline(y=threshold, color='r', linestyle='--', label=f'Threshold ({threshold:.4f})')
        
        # Highlight anomalies
        anomaly_times = [a['timestamp'] for a in results['anomalies']]
        anomaly_losses = [a['reconstruction_loss'] for a in results['anomalies']]
        axes[0].scatter(anomaly_times, anomaly_losses, color='red', s=50, zorder=5, label='Anomalies')
        
        axes[0].set_xlabel('Time (seconds)')
        axes[0].set_ylabel('Reconstruction Loss')
        axes[0].set_title(f'Reconstruction Loss Over Time\n{os.path.basename(results["file_path"])}')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot waveform if audio file is available
        if file_path and os.path.exists(file_path):
            try:
                audio, sr = librosa.load(file_path, sr=22050)
                time_axis = np.linspace(0, len(audio) / sr, len(audio))
                
                axes[1].plot(time_axis, audio, 'g-', alpha=0.7)
                axes[1].set_xlabel('Time (seconds)')
                axes[1].set_ylabel('Amplitude')
                axes[1].set_title('Audio Waveform')
                axes[1].grid(True, alpha=0.3)
                
                # Highlight anomaly regions
                for anomaly in results['anomalies']:
                    start_time = anomaly['timestamp']
                    end_time = start_time + 5.0  # 5-second window
                    axes[1].axvspan(start_time, end_time, alpha=0.3, color='red')
                
            except Exception as e:
                print(f"Warning: Could not load audio file {file_path}: {e}")
                axes[1].text(0.5, 0.5, f'Could not load audio file\n{file_path}', 
                            ha='center', va='center', transform=axes[1].transAxes)
        else:
            axes[1].text(0.5, 0.5, 'No audio file provided', 
                        ha='center', va='center', transform=axes[1].transAxes)
        
        plt.tight_layout()
        
        # Save plot
        if save_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"reconstruction_loss_{timestamp}.png"
            save_path = os.path.join(self.output_dir, filename)
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_spectrogram_with_anomalies(self, 
                                       file_path: str,
                                       results: Dict,
                                       save_path: str = None) -> str:
        """
        Plot spectrogram with anomaly regions highlighted.
        
        Args:
            file_path: Path to audio file
            results: Detection results dictionary
            save_path: Path to save the plot
            
        Returns:
            Path to saved plot
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found: {file_path}")
        
        # Load audio
        audio, sr = librosa.load(file_path, sr=22050)
        
        # Compute spectrogram
        stft = librosa.stft(audio)
        magnitude = np.abs(stft)
        db = librosa.amplitude_to_db(magnitude)
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Plot spectrogram
        img = librosa.display.specshow(db, sr=sr, x_axis='time', y_axis='hz', ax=ax)
        
        # Highlight anomaly regions
        for anomaly in results['anomalies']:
            start_time = anomaly['timestamp']
            end_time = start_time + 5.0  # 5-second window
            ax.axvspan(start_time, end_time, alpha=0.3, color='red')
        
        # Add colorbar
        plt.colorbar(img, ax=ax, format='%+2.0f dB')
        
        ax.set_title(f'Spectrogram with Anomaly Regions\n{os.path.basename(file_path)}')
        ax.set_xlabel('Time (seconds)')
        ax.set_ylabel('Frequency (Hz)')
        
        # Add anomaly count to plot
        anomaly_count = results.get('anomaly_count', 0)
        ax.text(0.02, 0.98, f'Anomalies: {anomaly_count}', 
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        
        # Save plot
        if save_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"spectrogram_anomalies_{timestamp}.png"
            save_path = os.path.join(self.output_dir, filename)
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_summary_statistics(self, 
                               results: Dict,
                               save_path: str = None) -> str:
        """
        Plot summary statistics for multiple files.
        
        Args:
            results: Detection results dictionary with 'files' and 'summary' keys
            save_path: Path to save the plot
            
        Returns:
            Path to saved plot
        """
        if 'files' not in results or 'summary' not in results:
            raise ValueError("Results must contain 'files' and 'summary' keys for summary visualization")
        
        files_data = results['files']
        summary = results['summary']
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Anomaly rate by file
        file_names = [os.path.basename(f['file_path']) for f in files_data]
        anomaly_rates = [f.get('anomaly_rate', 0) for f in files_data]
        
        axes[0, 0].bar(range(len(file_names)), anomaly_rates)
        axes[0, 0].set_xlabel('File')
        axes[0, 0].set_ylabel('Anomaly Rate')
        axes[0, 0].set_title('Anomaly Rate by File')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Distribution of reconstruction losses
        all_losses = []
        for file_data in files_data:
            if 'anomalies' in file_data:
                for anomaly in file_data['anomalies']:
                    all_losses.append(anomaly['reconstruction_loss'])
        
        if all_losses:
            axes[0, 1].hist(all_losses, bins=20, alpha=0.7, edgecolor='black')
            axes[0, 1].set_xlabel('Reconstruction Loss')
            axes[0, 1].set_ylabel('Frequency')
            axes[0, 1].set_title('Distribution of Reconstruction Losses')
        else:
            axes[0, 1].text(0.5, 0.5, 'No anomalies found', 
                           ha='center', va='center', transform=axes[0, 1].transAxes)
        
        # 3. Anomaly count by file
        anomaly_counts = [f.get('anomaly_count', 0) for f in files_data]
        axes[1, 0].bar(range(len(file_names)), anomaly_counts)
        axes[1, 0].set_xlabel('File')
        axes[1, 0].set_ylabel('Number of Anomalies')
        axes[1, 0].set_title('Anomaly Count by File')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 4. Summary statistics
        stats_text = f"""
        Total Files: {summary['total_files']}
        Files with Anomalies: {summary['files_with_anomalies']}
        Total Windows: {summary['total_windows']}
        Total Anomalies: {summary['total_anomalies']}
        Overall Anomaly Rate: {summary['overall_anomaly_rate']:.2%}
        Detection Date: {summary['detection_date']}
        """
        
        axes[1, 1].text(0.1, 0.5, stats_text, transform=axes[1, 1].transAxes,
                        fontsize=10, verticalalignment='center',
                        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        axes[1, 1].set_title('Summary Statistics')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        # Save plot
        if save_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"summary_statistics_{timestamp}.png"
            save_path = os.path.join(self.output_dir, filename)
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def create_anomaly_report(self, 
                             results: Dict,
                             output_path: str = None) -> str:
        """
        Create a comprehensive anomaly detection report.
        
        Args:
            results: Detection results dictionary
            output_path: Path to save the report
            
        Returns:
            Path to saved report
        """
        if output_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = os.path.join(self.output_dir, f"anomaly_report_{timestamp}.html")
        
        # Generate visualizations
        if 'anomalies' in results:  # Single file
            loss_plot = self.plot_reconstruction_loss(results)
            if 'file_path' in results:
                spec_plot = self.plot_spectrogram_with_anomalies(results['file_path'], results)
        else:  # Multiple files
            summary_plot = self.plot_summary_statistics(results)
        
        # Create HTML report
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Anomaly Detection Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 20px 0; }}
                .anomaly {{ background-color: #ffe6e6; padding: 10px; margin: 5px 0; border-radius: 3px; }}
                .normal {{ background-color: #e6ffe6; padding: 10px; margin: 5px 0; border-radius: 3px; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Guitar Groove Deviance - Anomaly Detection Report</h1>
                <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
        """
        
        if 'anomalies' in results:  # Single file results
            html_content += f"""
            <div class="section">
                <h2>File Analysis: {os.path.basename(results['file_path'])}</h2>
                <p><strong>Total Windows:</strong> {results['total_windows']}</p>
                <p><strong>Anomalies Found:</strong> {results['anomaly_count']}</p>
                <p><strong>Anomaly Rate:</strong> {results['anomaly_rate']:.2%}</p>
                <p><strong>Mean Reconstruction Loss:</strong> {results.get('mean_reconstruction_loss', 0):.6f}</p>
                <p><strong>Threshold:</strong> {results.get('threshold', 0):.6f}</p>
                
                <h3>Anomaly Details:</h3>
            """
            
            if results['anomalies']:
                for anomaly in results['anomalies']:
                    html_content += f"""
                    <div class="anomaly">
                        <strong>Time:</strong> {anomaly['timestamp']:.2f}s<br>
                        <strong>Reconstruction Loss:</strong> {anomaly['reconstruction_loss']:.6f}<br>
                        <strong>Severity:</strong> {anomaly['severity']:.2f}
                    </div>
                    """
            else:
                html_content += "<div class='normal'>No anomalies detected in this file.</div>"
            
            html_content += f"""
                <h3>Visualizations:</h3>
                <p><a href="{os.path.basename(loss_plot)}">Reconstruction Loss Plot</a></p>
            """
            
            if 'file_path' in results and os.path.exists(results['file_path']):
                html_content += f"<p><a href='{os.path.basename(spec_plot)}'>Spectrogram with Anomalies</a></p>"
        
        else:  # Multiple files results
            summary = results['summary']
            html_content += f"""
            <div class="section">
                <h2>Summary Statistics</h2>
                <p><strong>Total Files:</strong> {summary['total_files']}</p>
                <p><strong>Files with Anomalies:</strong> {summary['files_with_anomalies']}</p>
                <p><strong>Total Windows:</strong> {summary['total_windows']}</p>
                <p><strong>Total Anomalies:</strong> {summary['total_anomalies']}</p>
                <p><strong>Overall Anomaly Rate:</strong> {summary['overall_anomaly_rate']:.2%}</p>
                
                <h3>File-by-File Results:</h3>
                <table>
                    <tr>
                        <th>File</th>
                        <th>Windows</th>
                        <th>Anomalies</th>
                        <th>Anomaly Rate</th>
                    </tr>
            """
            
            for file_data in results['files']:
                html_content += f"""
                    <tr>
                        <td>{os.path.basename(file_data['file_path'])}</td>
                        <td>{file_data.get('total_windows', 0)}</td>
                        <td>{file_data.get('anomaly_count', 0)}</td>
                        <td>{file_data.get('anomaly_rate', 0):.2%}</td>
                    </tr>
                """
            
            html_content += "</table>"
            html_content += f"<h3>Visualizations:</h3><p><a href='{os.path.basename(summary_plot)}'>Summary Statistics Plot</a></p>"
        
        html_content += """
            </div>
        </body>
        </html>
        """
        
        # Save HTML report
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        print(f"Anomaly report saved to {output_path}")
        return output_path


def main():
    """Test the visualizer."""
    # Create sample results for testing
    sample_results = {
        'file_path': 'test_audio.wav',
        'anomalies': [
            {'window_index': 5, 'timestamp': 12.5, 'reconstruction_loss': 0.15, 'severity': 1.5},
            {'window_index': 8, 'timestamp': 20.0, 'reconstruction_loss': 0.18, 'severity': 1.8}
        ],
        'total_windows': 20,
        'anomaly_count': 2,
        'anomaly_rate': 0.1,
        'mean_reconstruction_loss': 0.08,
        'threshold': 0.1
    }
    
    visualizer = AnomalyVisualizer()
    
    # Test single file visualization
    loss_plot = visualizer.plot_reconstruction_loss(sample_results)
    print(f"Reconstruction loss plot saved to: {loss_plot}")
    
    # Test summary visualization
    summary_results = {
        'files': [
            {'file_path': 'file1.wav', 'total_windows': 20, 'anomaly_count': 2, 'anomaly_rate': 0.1},
            {'file_path': 'file2.wav', 'total_windows': 15, 'anomaly_count': 0, 'anomaly_rate': 0.0}
        ],
        'summary': {
            'total_files': 2,
            'files_with_anomalies': 1,
            'total_windows': 35,
            'total_anomalies': 2,
            'overall_anomaly_rate': 0.057,
            'detection_date': datetime.now().isoformat()
        }
    }
    
    summary_plot = visualizer.plot_summary_statistics(summary_results)
    print(f"Summary statistics plot saved to: {summary_plot}")
    
    # Test HTML report
    report_path = visualizer.create_anomaly_report(sample_results)
    print(f"HTML report saved to: {report_path}")


if __name__ == "__main__":
    main()
