#!/usr/bin/env python3
"""
Data Utilities Module
Handles data preprocessing, feature extraction, and dataset management
for genetic and neural analysis
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.decomposition import PCA, FastICA
from sklearn.manifold import TSNE
import random
from typing import List, Dict, Tuple, Optional, Union
import pickle
import json
from pathlib import Path


class GeneticDataProcessor:
    """Process genetic data including sequences, variants, and expression data."""
    
    def __init__(self):
        self.nucleotide_encoder = {'A': 0, 'T': 1, 'G': 2, 'C': 3}
        self.amino_acid_encoder = {}
        self.scaler = StandardScaler()
        
    def encode_dna_sequence(self, sequence: str, method: str = 'onehot') -> np.ndarray:
        """Encode DNA sequence into numerical format."""
        sequence = sequence.upper()
        
        if method == 'onehot':
            # One-hot encoding: each nucleotide becomes [1,0,0,0], [0,1,0,0], etc.
            encoded = np.zeros((len(sequence), 4))
            for i, nucleotide in enumerate(sequence):
                if nucleotide in self.nucleotide_encoder:
                    encoded[i, self.nucleotide_encoder[nucleotide]] = 1
            return encoded.flatten()  # Flatten for ML algorithms
            
        elif method == 'integer':
            # Integer encoding: A=0, T=1, G=2, C=3
            encoded = []
            for nucleotide in sequence:
                encoded.append(self.nucleotide_encoder.get(nucleotide, -1))
            return np.array(encoded)
            
        elif method == 'kmer':
            # K-mer frequency encoding
            return self.extract_kmer_features(sequence, k=3)
    
    def extract_kmer_features(self, sequence: str, k: int = 3) -> np.ndarray:
        """Extract k-mer frequency features from DNA sequence."""
        nucleotides = ['A', 'T', 'G', 'C']
        
        # Generate all possible k-mers
        def generate_kmers(k):
            if k == 1:
                return nucleotides
            else:
                prev_kmers = generate_kmers(k-1)
                kmers = []
                for prev in prev_kmers:
                    for nuc in nucleotides:
                        kmers.append(prev + nuc)
                return kmers
        
        possible_kmers = generate_kmers(k)
        kmer_counts = {kmer: 0 for kmer in possible_kmers}
        
        # Count k-mers in sequence
        for i in range(len(sequence) - k + 1):
            kmer = sequence[i:i+k]
            if kmer in kmer_counts:
                kmer_counts[kmer] += 1
        
        # Convert to frequency
        total_kmers = sum(kmer_counts.values())
        if total_kmers > 0:
            kmer_freqs = [count / total_kmers for count in kmer_counts.values()]
        else:
            kmer_freqs = [0] * len(possible_kmers)
        
        return np.array(kmer_freqs)
    
    def process_variant_data(self, variants: List[Dict]) -> pd.DataFrame:
        """Process genetic variant data into features."""
        features = []
        
        for variant in variants:
            feature_vector = {
                'position': variant.get('position', 0),
                'ref_nucleotide': self.nucleotide_encoder.get(variant.get('reference', 'A'), 0),
                'alt_nucleotide': self.nucleotide_encoder.get(variant.get('variant', 'A'), 0),
                'variant_type': 1 if variant.get('type') == 'substitution' else 0,
                'transition': self._is_transition(variant.get('reference', 'A'), variant.get('variant', 'A')),
                'gc_content_change': self._gc_content_change(variant.get('reference', 'A'), variant.get('variant', 'A'))
            }
            features.append(feature_vector)
        
        return pd.DataFrame(features)
    
    def _is_transition(self, ref: str, alt: str) -> int:
        """Check if variant is a transition (A<->G, C<->T) vs transversion."""
        transitions = [('A', 'G'), ('G', 'A'), ('C', 'T'), ('T', 'C')]
        return 1 if (ref, alt) in transitions else 0
    
    def _gc_content_change(self, ref: str, alt: str) -> int:
        """Calculate GC content change from variant."""
        gc_nucleotides = ['G', 'C']
        ref_gc = 1 if ref in gc_nucleotides else 0
        alt_gc = 1 if alt in gc_nucleotides else 0
        return alt_gc - ref_gc


class ExpressionDataProcessor:
    """Process gene expression data with normalization and feature selection."""
    
    def __init__(self):
        self.scaler = None
        self.feature_selector = None
        self.selected_features = None
        
    def normalize_expression(self, expression_data: pd.DataFrame, method: str = 'zscore') -> pd.DataFrame:
        """Normalize gene expression data."""
        if method == 'zscore':
            # Z-score normalization (mean=0, std=1)
            self.scaler = StandardScaler()
            normalized = self.scaler.fit_transform(expression_data)
            return pd.DataFrame(normalized, 
                              index=expression_data.index, 
                              columns=expression_data.columns)
            
        elif method == 'minmax':
            # Min-max normalization (0-1 range)
            self.scaler = MinMaxScaler()
            normalized = self.scaler.fit_transform(expression_data)
            return pd.DataFrame(normalized, 
                              index=expression_data.index, 
                              columns=expression_data.columns)
            
        elif method == 'log2':
            # Log2 transformation (common for expression data)
            # Add pseudocount to avoid log(0)
            log_data = np.log2(expression_data + 1)
            return log_data
            
        elif method == 'quantile':
            # Quantile normalization
            return self._quantile_normalize(expression_data)
    
    def _quantile_normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """Perform quantile normalization."""
        # Sort each column
        sorted_data = np.sort(df.values, axis=0)
        
        # Calculate mean of each rank across samples
        rank_means = np.mean(sorted_data, axis=1)
        
        # Replace values with rank means
        normalized = np.zeros_like(df.values)
        for col in range(df.shape[1]):
            # Get ranks for this column
            ranks = df.iloc[:, col].rank(method='min').values.astype(int) - 1
            normalized[:, col] = rank_means[ranks]
        
        return pd.DataFrame(normalized, index=df.index, columns=df.columns)
    
    def select_features(self, X: pd.DataFrame, y: pd.Series, 
                       method: str = 'f_test', k: int = 100) -> pd.DataFrame:
        """Select most informative features."""
        if method == 'f_test':
            self.feature_selector = SelectKBest(score_func=f_classif, k=k)
        elif method == 'mutual_info':
            self.feature_selector = SelectKBest(score_func=mutual_info_classif, k=k)
        
        # Fit and transform
        X_selected = self.feature_selector.fit_transform(X, y)
        
        # Get selected feature names
        selected_mask = self.feature_selector.get_support()
        self.selected_features = X.columns[selected_mask].tolist()
        
        return pd.DataFrame(X_selected, 
                          index=X.index, 
                          columns=self.selected_features)
    
    def batch_correct(self, expression_data: pd.DataFrame, 
                     batch_info: pd.Series) -> pd.DataFrame:
        """Simple batch effect correction using centering."""
        corrected_data = expression_data.copy()
        
        for batch in batch_info.unique():
            batch_mask = batch_info == batch
            batch_data = corrected_data.loc[batch_mask]
            
            # Center each batch to have mean 0
            batch_mean = batch_data.mean()
            corrected_data.loc[batch_mask] = batch_data - batch_mean
        
        return corrected_data


class NeuralDataProcessor:
    """Process neural/brain imaging data."""
    
    def __init__(self):
        self.pca = None
        self.ica = None
        
    def preprocess_eeg(self, eeg_data: np.ndarray, sampling_rate: int = 1000) -> Dict:
        """Preprocess EEG data with filtering and artifact removal."""
        processed_data = eeg_data.copy()
        
        # Simple high-pass filter (remove slow drifts)
        from scipy import signal
        b, a = signal.butter(4, 1.0 / (sampling_rate/2), btype='high')
        processed_data = signal.filtfilt(b, a, processed_data, axis=1)
        
        # Simple low-pass filter (remove high-frequency noise)
        b, a = signal.butter(4, 50.0 / (sampling_rate/2), btype='low')
        processed_data = signal.filtfilt(b, a, processed_data, axis=1)
        
        # Z-score normalization per channel
        for ch in range(processed_data.shape[0]):
            processed_data[ch] = (processed_data[ch] - np.mean(processed_data[ch])) / np.std(processed_data[ch])
        
        return {
            'data': processed_data,
            'preprocessing_steps': ['highpass_1Hz', 'lowpass_50Hz', 'zscore_norm']
        }
    
    def extract_time_domain_features(self, signal: np.ndarray) -> Dict:
        """Extract time domain features from neural signals."""
        features = {
            'mean': np.mean(signal),
            'std': np.std(signal),
            'variance': np.var(signal),
            'skewness': self._calculate_skewness(signal),
            'kurtosis': self._calculate_kurtosis(signal),
            'rms': np.sqrt(np.mean(signal**2)),
            'peak_to_peak': np.ptp(signal),
            'zero_crossings': self._count_zero_crossings(signal)
        }
        return features
    
    def extract_frequency_domain_features(self, signal: np.ndarray, 
                                        sampling_rate: int = 1000) -> Dict:
        """Extract frequency domain features."""
        # FFT
        fft = np.fft.fft(signal)
        freqs = np.fft.fftfreq(len(signal), 1/sampling_rate)
        power = np.abs(fft)**2
        
        # Keep positive frequencies only
        pos_mask = freqs >= 0
        freqs = freqs[pos_mask]
        power = power[pos_mask]
        
        # Define frequency bands
        bands = {
            'delta': (1, 4),
            'theta': (4, 8),
            'alpha': (8, 13),
            'beta': (13, 30),
            'gamma': (30, 50)
        }
        
        # Calculate band powers
        band_powers = {}
        total_power = np.sum(power)
        
        for band_name, (low_freq, high_freq) in bands.items():
            band_mask = (freqs >= low_freq) & (freqs <= high_freq)
            band_power = np.sum(power[band_mask])
            band_powers[f'{band_name}_power'] = band_power
            band_powers[f'{band_name}_relative'] = band_power / total_power if total_power > 0 else 0
        
        # Additional frequency features
        features = {
            'dominant_frequency': freqs[np.argmax(power)],
            'spectral_centroid': np.sum(freqs * power) / np.sum(power) if np.sum(power) > 0 else 0,
            'spectral_bandwidth': self._calculate_spectral_bandwidth(freqs, power),
            **band_powers
        }
        
        return features
    
    def _calculate_skewness(self, data: np.ndarray) -> float:
        """Calculate skewness."""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0
        return np.mean(((data - mean) / std) ** 3)
    
    def _calculate_kurtosis(self, data: np.ndarray) -> float:
        """Calculate kurtosis."""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0
        return np.mean(((data - mean) / std) ** 4) - 3
    
    def _count_zero_crossings(self, data: np.ndarray) -> int:
        """Count zero crossings."""
        return np.sum(np.diff(np.sign(data)) != 0)
    
    def _calculate_spectral_bandwidth(self, freqs: np.ndarray, power: np.ndarray) -> float:
        """Calculate spectral bandwidth."""
        if np.sum(power) == 0:
            return 0
        
        centroid = np.sum(freqs * power) / np.sum(power)
        bandwidth = np.sqrt(np.sum(((freqs - centroid) ** 2) * power) / np.sum(power))
        return bandwidth
    
    def apply_pca(self, data: np.ndarray, n_components: int = 10) -> Dict:
        """Apply PCA for dimensionality reduction."""
        self.pca = PCA(n_components=n_components)
        transformed_data = self.pca.fit_transform(data)
        
        return {
            'transformed_data': transformed_data,
            'explained_variance_ratio': self.pca.explained_variance_ratio_,
            'components': self.pca.components_
        }
    
    def apply_ica(self, data: np.ndarray, n_components: int = 10) -> Dict:
        """Apply ICA for source separation."""
        self.ica = FastICA(n_components=n_components, random_state=42)
        sources = self.ica.fit_transform(data)
        
        return {
            'sources': sources,
            'mixing_matrix': self.ica.mixing_,
            'components': self.ica.components_
        }


class DatasetManager:
    """Manage datasets, splits, and data loading/saving."""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
    def save_dataset(self, data: Union[pd.DataFrame, np.ndarray], 
                    filename: str, metadata: Dict = None):
        """Save dataset to disk."""
        filepath = self.data_dir / filename
        
        if isinstance(data, pd.DataFrame):
            data.to_pickle(str(filepath))
        else:
            np.save(str(filepath), data)
        
        # Save metadata
        if metadata:
            metadata_file = filepath.with_suffix('.json')
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)
    
    def load_dataset(self, filename: str) -> Tuple[Union[pd.DataFrame, np.ndarray], Dict]:
        """Load dataset from disk."""
        filepath = self.data_dir / filename
        
        # Load data
        if filepath.suffix == '.pkl':
            data = pd.read_pickle(str(filepath))
        else:
            data = np.load(str(filepath))
        
        # Load metadata
        metadata_file = filepath.with_suffix('.json')
        metadata = {}
        if metadata_file.exists():
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
        
        return data, metadata
    
    def create_train_test_split(self, X: pd.DataFrame, y: pd.Series, 
                              test_size: float = 0.2, 
                              stratify: bool = True) -> Dict:
        """Create train/test split with optional stratification."""
        from sklearn.model_selection import train_test_split
        
        stratify_param = y if stratify else None
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, 
            stratify=stratify_param, 
            random_state=42
        )
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test
        }


def main():
    """Demonstrate data processing capabilities."""
    print("=== Data Utilities Demo ===")
    
    # Test genetic data processing
    print("\n1. Genetic Data Processing:")
    genetic_processor = GeneticDataProcessor()
    
    # Test DNA encoding
    test_sequence = "ATGCGATCGTAGC"
    onehot_encoded = genetic_processor.encode_dna_sequence(test_sequence, 'onehot')
    kmer_features = genetic_processor.encode_dna_sequence(test_sequence, 'kmer')
    
    print(f"Original sequence: {test_sequence}")
    print(f"One-hot encoded length: {len(onehot_encoded)}")
    print(f"K-mer features length: {len(kmer_features)}")
    
    # Test expression data processing
    print("\n2. Expression Data Processing:")
    expression_processor = ExpressionDataProcessor()
    
    # Generate synthetic expression data
    np.random.seed(42)
    n_samples, n_genes = 50, 200
    expression_data = pd.DataFrame(
        np.random.lognormal(0, 1, (n_samples, n_genes)),
        columns=[f"Gene_{i}" for i in range(n_genes)],
        index=[f"Sample_{i}" for i in range(n_samples)]
    )
    
    # Test normalization
    normalized = expression_processor.normalize_expression(expression_data, 'zscore')
    print(f"Original data mean: {expression_data.mean().mean():.3f}")
    print(f"Normalized data mean: {normalized.mean().mean():.3f}")
    
    # Test neural data processing
    print("\n3. Neural Data Processing:")
    neural_processor = NeuralDataProcessor()
    
    # Generate synthetic EEG signal
    duration = 1.0  # seconds
    sampling_rate = 1000
    n_samples = int(duration * sampling_rate)
    time = np.linspace(0, duration, n_samples)
    
    # Simple synthetic EEG with alpha rhythm
    eeg_signal = np.sin(2 * np.pi * 10 * time) + 0.5 * np.random.randn(n_samples)
    
    # Extract features
    time_features = neural_processor.extract_time_domain_features(eeg_signal)
    freq_features = neural_processor.extract_frequency_domain_features(eeg_signal, sampling_rate)
    
    print(f"Time domain features: {len(time_features)}")
    print(f"Frequency domain features: {len(freq_features)}")
    print(f"Dominant frequency: {freq_features['dominant_frequency']:.1f} Hz")
    
    # Test dataset management
    print("\n4. Dataset Management:")
    dataset_manager = DatasetManager()
    
    # Save and load test
    test_data = pd.DataFrame({'A': [1, 2, 3], 'B': [4, 5, 6]})
    test_metadata = {'description': 'test dataset', 'created': 'demo'}
    
    dataset_manager.save_dataset(test_data, 'test_data.pkl', test_metadata)
    loaded_data, loaded_metadata = dataset_manager.load_dataset('test_data.pkl')
    
    print(f"Saved and loaded data successfully")
    print(f"Data shape: {loaded_data.shape}")
    print(f"Metadata: {loaded_metadata}")
    
    print("\n=== Data Utilities Demo Complete ===")


if __name__ == "__main__":
    main()