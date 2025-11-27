#!/usr/bin/env python3
"""
Neural Models Module for Brain-Inspired Architectures
Implements various neural network architectures inspired by brain structures
"""

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import train_test_split
import random
from typing import List, Dict, Tuple, Optional, Callable
import json


class NeuronModel:
    """Simple neuron model with activation functions."""
    
    def __init__(self, activation: str = 'sigmoid'):
        self.activation = activation
        self.weights = None
        self.bias = 0.0
        
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def relu(self, x):
        return np.maximum(0, x)
    
    def tanh(self, x):
        return np.tanh(x)
    
    def leaky_relu(self, x, alpha=0.01):
        return np.where(x > 0, x, alpha * x)
    
    def activate(self, x):
        """Apply activation function."""
        if self.activation == 'sigmoid':
            return self.sigmoid(x)
        elif self.activation == 'relu':
            return self.relu(x)
        elif self.activation == 'tanh':
            return self.tanh(x)
        elif self.activation == 'leaky_relu':
            return self.leaky_relu(x)
        else:
            return x  # linear
    
    def forward(self, inputs):
        """Forward pass through neuron."""
        if self.weights is None:
            self.weights = np.random.normal(0, 0.1, len(inputs))
        
        weighted_sum = np.dot(inputs, self.weights) + self.bias
        return self.activate(weighted_sum)


class CorticalColumn:
    """Model of a cortical column with layered structure."""
    
    def __init__(self, input_size: int, layer_sizes: List[int]):
        self.input_size = input_size
        self.layer_sizes = layer_sizes
        self.layers = []
        
        # Initialize layers
        prev_size = input_size
        for layer_size in layer_sizes:
            layer = []
            for _ in range(layer_size):
                layer.append(NeuronModel())
            self.layers.append(layer)
            prev_size = layer_size
    
    def process(self, inputs: np.ndarray) -> np.ndarray:
        """Process inputs through cortical column layers."""
        current_input = inputs
        
        for layer in self.layers:
            layer_output = []
            for neuron in layer:
                output = neuron.forward(current_input)
                layer_output.append(output)
            current_input = np.array(layer_output)
        
        return current_input


class BrainInspiredNetwork:
    """Brain-inspired neural network with specialized regions."""
    
    def __init__(self):
        self.regions = {}
        self.connections = {}
        self.scaler = StandardScaler()
        
    def add_region(self, name: str, region_type: str, **kwargs):
        """Add a brain region to the network."""
        if region_type == 'cortical':
            input_size = kwargs.get('input_size', 10)
            layer_sizes = kwargs.get('layer_sizes', [20, 15, 10])
            self.regions[name] = CorticalColumn(input_size, layer_sizes)
        elif region_type == 'mlp':
            self.regions[name] = MLPClassifier(**kwargs)
        
    def add_connection(self, from_region: str, to_region: str, strength: float = 1.0):
        """Add connection between brain regions."""
        if from_region not in self.connections:
            self.connections[from_region] = []
        self.connections[from_region].append({'to': to_region, 'strength': strength})
    
    def get_network_topology(self) -> Dict:
        """Get network topology information."""
        return {
            'regions': list(self.regions.keys()),
            'connections': self.connections
        }


class CognitiveModel:
    """Model for cognitive processes and decision making."""
    
    def __init__(self):
        self.memory_capacity = 1000
        self.working_memory = []
        self.long_term_memory = {}
        self.attention_weights = None
        
    def store_memory(self, pattern: np.ndarray, label: str, memory_type: str = 'long_term'):
        """Store pattern in memory."""
        if memory_type == 'working':
            if len(self.working_memory) >= 7:  # Miller's magic number
                self.working_memory.pop(0)
            self.working_memory.append({'pattern': pattern, 'label': label})
        else:
            memory_id = len(self.long_term_memory)
            self.long_term_memory[memory_id] = {'pattern': pattern, 'label': label}
    
    def recall_memory(self, query_pattern: np.ndarray, threshold: float = 0.8) -> List[Dict]:
        """Recall memories similar to query pattern."""
        matches = []
        
        for memory_id, memory in self.long_term_memory.items():
            similarity = self.calculate_similarity(query_pattern, memory['pattern'])
            if similarity >= threshold:
                matches.append({
                    'memory_id': memory_id,
                    'pattern': memory['pattern'],
                    'label': memory['label'],
                    'similarity': similarity
                })
        
        return sorted(matches, key=lambda x: x['similarity'], reverse=True)
    
    def calculate_similarity(self, pattern1: np.ndarray, pattern2: np.ndarray) -> float:
        """Calculate similarity between two patterns."""
        if len(pattern1) != len(pattern2):
            return 0.0
        
        # Cosine similarity
        dot_product = np.dot(pattern1, pattern2)
        norm1 = np.linalg.norm(pattern1)
        norm2 = np.linalg.norm(pattern2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def apply_attention(self, inputs: np.ndarray, attention_pattern: np.ndarray) -> np.ndarray:
        """Apply attention mechanism to inputs."""
        if len(inputs) != len(attention_pattern):
            attention_pattern = np.ones(len(inputs))
        
        # Normalize attention weights
        attention_weights = attention_pattern / np.sum(attention_pattern)
        return inputs * attention_weights


class NeuralPlasticityModel:
    """Model neural plasticity and learning mechanisms."""
    
    def __init__(self):
        self.synaptic_weights = {}
        self.learning_rate = 0.01
        self.decay_rate = 0.001
        
    def hebbian_learning(self, pre_activity: np.ndarray, post_activity: np.ndarray, 
                        connection_id: str) -> np.ndarray:
        """Implement Hebbian learning rule: neurons that fire together, wire together."""
        if connection_id not in self.synaptic_weights:
            self.synaptic_weights[connection_id] = np.random.normal(0, 0.1, 
                                                                   (len(post_activity), len(pre_activity)))
        
        weights = self.synaptic_weights[connection_id]
        
        # Hebbian update: ΔW = η * post * pre^T
        weight_update = self.learning_rate * np.outer(post_activity, pre_activity)
        weights += weight_update
        
        # Apply decay
        weights *= (1 - self.decay_rate)
        
        self.synaptic_weights[connection_id] = weights
        return weights
    
    def spike_timing_dependent_plasticity(self, pre_spike_times: List[float], 
                                        post_spike_times: List[float],
                                        connection_id: str) -> float:
        """Implement STDP: timing-dependent synaptic plasticity."""
        if connection_id not in self.synaptic_weights:
            self.synaptic_weights[connection_id] = 0.5
        
        weight_change = 0.0
        
        for pre_time in pre_spike_times:
            for post_time in post_spike_times:
                dt = post_time - pre_time
                
                if dt > 0:  # Post after pre -> potentiation
                    weight_change += 0.1 * np.exp(-dt / 20.0)
                elif dt < 0:  # Pre after post -> depression
                    weight_change -= 0.05 * np.exp(dt / 20.0)
        
        self.synaptic_weights[connection_id] += weight_change
        self.synaptic_weights[connection_id] = np.clip(self.synaptic_weights[connection_id], 0, 1)
        
        return self.synaptic_weights[connection_id]


class BrainActivitySimulator:
    """Simulate brain activity patterns and oscillations."""
    
    def __init__(self):
        self.sampling_rate = 1000  # Hz
        self.frequency_bands = {
            'delta': (1, 4),
            'theta': (4, 8),
            'alpha': (8, 13),
            'beta': (13, 30),
            'gamma': (30, 100)
        }
    
    def generate_eeg_signal(self, duration: float, channels: int = 32) -> Dict:
        """Generate synthetic EEG signal."""
        n_samples = int(duration * self.sampling_rate)
        time = np.linspace(0, duration, n_samples)
        
        signals = np.zeros((channels, n_samples))
        
        for ch in range(channels):
            # Add multiple frequency components
            for band, (low_freq, high_freq) in self.frequency_bands.items():
                freq = np.random.uniform(low_freq, high_freq)
                amplitude = np.random.uniform(0.1, 2.0)
                phase = np.random.uniform(0, 2*np.pi)
                
                signals[ch] += amplitude * np.sin(2 * np.pi * freq * time + phase)
            
            # Add noise
            signals[ch] += np.random.normal(0, 0.5, n_samples)
        
        return {
            'signals': signals,
            'time': time,
            'sampling_rate': self.sampling_rate,
            'channel_names': [f'CH{i+1}' for i in range(channels)]
        }
    
    def analyze_frequency_content(self, signal: np.ndarray) -> Dict:
        """Analyze frequency content of signal."""
        fft = np.fft.fft(signal)
        freqs = np.fft.fftfreq(len(signal), 1/self.sampling_rate)
        power = np.abs(fft) ** 2
        
        # Calculate power in each frequency band
        band_power = {}
        for band, (low_freq, high_freq) in self.frequency_bands.items():
            band_mask = (freqs >= low_freq) & (freqs <= high_freq)
            band_power[band] = np.sum(power[band_mask])
        
        return {
            'frequencies': freqs[:len(freqs)//2],
            'power': power[:len(power)//2],
            'band_power': band_power
        }
    
    def simulate_brain_states(self, n_states: int = 5, duration: float = 10.0) -> Dict:
        """Simulate different brain states (awake, sleep stages, etc.)."""
        states = ['awake', 'drowsy', 'light_sleep', 'deep_sleep', 'rem_sleep']
        
        state_patterns = {}
        for i, state in enumerate(states[:n_states]):
            # Each state has different frequency characteristics
            if state == 'awake':
                dominant_bands = ['alpha', 'beta']
            elif state == 'drowsy':
                dominant_bands = ['theta', 'alpha']
            elif state == 'light_sleep':
                dominant_bands = ['theta', 'delta']
            elif state == 'deep_sleep':
                dominant_bands = ['delta']
            else:  # REM sleep
                dominant_bands = ['theta', 'beta']
            
            # Generate signal with state-specific characteristics
            eeg_data = self.generate_eeg_signal(duration, channels=8)
            
            state_patterns[state] = {
                'eeg_data': eeg_data,
                'dominant_bands': dominant_bands,
                'characteristics': f"Brain state: {state}"
            }
        
        return state_patterns


def create_brain_inspired_classifier(input_size: int, n_classes: int) -> MLPClassifier:
    """Create a brain-inspired multi-layer classifier."""
    # Architecture inspired by cortical layers
    hidden_layers = (
        input_size * 2,    # Input layer expansion
        input_size,        # Feature extraction
        input_size // 2,   # Compression
        n_classes * 2      # Pre-output processing
    )
    
    classifier = MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation='tanh',  # More brain-like than ReLU
        solver='adam',
        learning_rate_init=0.001,
        max_iter=1000,
        random_state=42
    )
    
    return classifier


def main():
    """Demonstrate neural modeling capabilities."""
    print("=== Neural Models Demo ===")
    
    # Test basic neuron model
    print("\n1. Basic Neuron Model:")
    neuron = NeuronModel(activation='sigmoid')
    test_input = np.array([0.5, -0.3, 0.8, 0.1])
    output = neuron.forward(test_input)
    print(f"Neuron output: {output:.4f}")
    
    # Test cortical column
    print("\n2. Cortical Column Model:")
    column = CorticalColumn(input_size=4, layer_sizes=[8, 6, 3])
    column_output = column.process(test_input)
    print(f"Cortical column output: {column_output}")
    
    # Test cognitive model
    print("\n3. Cognitive Model:")
    cognitive = CognitiveModel()
    
    # Store some memories
    pattern1 = np.array([1, 0, 1, 0])
    pattern2 = np.array([0, 1, 0, 1])
    pattern3 = np.array([1, 0, 0, 1])
    
    cognitive.store_memory(pattern1, "Pattern A")
    cognitive.store_memory(pattern2, "Pattern B")
    cognitive.store_memory(pattern3, "Pattern C")
    
    # Test memory recall
    query = np.array([1, 0, 1, 1])
    matches = cognitive.recall_memory(query, threshold=0.5)
    print(f"Memory matches found: {len(matches)}")
    for match in matches:
        print(f"  - {match['label']}: similarity {match['similarity']:.3f}")
    
    # Test neural plasticity
    print("\n4. Neural Plasticity:")
    plasticity = NeuralPlasticityModel()
    
    pre_activity = np.array([0.8, 0.2, 0.6])
    post_activity = np.array([0.9, 0.1])
    
    weights = plasticity.hebbian_learning(pre_activity, post_activity, "test_connection")
    print(f"Updated synaptic weights shape: {weights.shape}")
    
    # Test brain activity simulation
    print("\n5. Brain Activity Simulation:")
    simulator = BrainActivitySimulator()
    
    eeg_data = simulator.generate_eeg_signal(duration=2.0, channels=4)
    print(f"Generated EEG data shape: {eeg_data['signals'].shape}")
    
    # Analyze first channel
    freq_analysis = simulator.analyze_frequency_content(eeg_data['signals'][0])
    print("Frequency band power:")
    for band, power in freq_analysis['band_power'].items():
        print(f"  {band}: {power:.2f}")
    
    # Test brain-inspired classifier
    print("\n6. Brain-Inspired Classifier:")
    from sklearn.datasets import make_classification
    
    X, y = make_classification(n_samples=200, n_features=10, n_classes=3, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    classifier = create_brain_inspired_classifier(input_size=10, n_classes=3)
    classifier.fit(X_train, y_train)
    
    predictions = classifier.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Brain-inspired classifier accuracy: {accuracy:.4f}")
    
    print("\n=== Neural Models Demo Complete ===")


if __name__ == "__main__":
    main()