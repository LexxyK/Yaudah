#!/usr/bin/env python3
"""
Visualization Module
Create plots and visualizations for genetic and neural data analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Optional, Union
import networkx as nx
from matplotlib.patches import Rectangle
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class GeneticVisualizer:
    """Visualize genetic data including sequences, expressions, and networks."""
    
    def __init__(self):
        self.colors = {
            'A': '#FF6B6B',  # Red
            'T': '#4ECDC4',  # Teal
            'G': '#45B7D1',  # Blue
            'C': '#96CEB4'   # Green
        }
        
    def plot_dna_sequence(self, sequence: str, title: str = "DNA Sequence", 
                         max_length: int = 100) -> plt.Figure:
        """Visualize DNA sequence as colored bars."""
        if len(sequence) > max_length:
            sequence = sequence[:max_length]
            title += f" (first {max_length} bp)"
        
        fig, ax = plt.subplots(figsize=(12, 2))
        
        for i, nucleotide in enumerate(sequence):
            color = self.colors.get(nucleotide, 'gray')
            rect = Rectangle((i, 0), 1, 1, facecolor=color, edgecolor='white', linewidth=0.5)
            ax.add_patch(rect)
            
            # Add nucleotide label if sequence is short enough
            if len(sequence) <= 50:
                ax.text(i + 0.5, 0.5, nucleotide, ha='center', va='center', 
                       fontweight='bold', fontsize=8)
        
        ax.set_xlim(0, len(sequence))
        ax.set_ylim(0, 1)
        ax.set_xlabel('Position')
        ax.set_title(title)
        ax.set_yticks([])
        
        # Add legend
        legend_elements = [plt.Rectangle((0,0),1,1, facecolor=color, label=nuc) 
                          for nuc, color in self.colors.items()]
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.1, 1))
        
        plt.tight_layout()
        return fig
    
    def plot_gc_content(self, sequences: List[str], labels: List[str] = None, 
                       window_size: int = 50) -> plt.Figure:
        """Plot GC content along sequences."""
        if labels is None:
            labels = [f"Sequence {i+1}" for i in range(len(sequences))]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for seq, label in zip(sequences, labels):
            gc_content = []
            positions = []
            
            for i in range(0, len(seq) - window_size + 1, window_size // 2):
                window = seq[i:i + window_size]
                gc_count = window.count('G') + window.count('C')
                gc_content.append(gc_count / len(window))
                positions.append(i + window_size // 2)
            
            ax.plot(positions, gc_content, label=label, linewidth=2)
        
        ax.set_xlabel('Position (bp)')
        ax.set_ylabel('GC Content')
        ax.set_title(f'GC Content (window size: {window_size} bp)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_mutation_spectrum(self, mutations: List[Dict]) -> plt.Figure:
        """Plot mutation spectrum showing types of mutations."""
        if not mutations:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.text(0.5, 0.5, 'No mutations to display', ha='center', va='center', 
                   transform=ax.transAxes, fontsize=16)
            return fig
        
        # Count mutation types
        substitutions = {}
        for mut in mutations:
            if mut.get('type') == 'substitution':
                ref = mut.get('reference', 'N')
                alt = mut.get('variant', 'N')
                mut_type = f"{ref}>{alt}"
                substitutions[mut_type] = substitutions.get(mut_type, 0) + 1
        
        if not substitutions:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.text(0.5, 0.5, 'No substitution mutations found', ha='center', va='center', 
                   transform=ax.transAxes, fontsize=16)
            return fig
        
        # Create plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Mutation spectrum bar plot
        mut_types = list(substitutions.keys())
        counts = list(substitutions.values())
        
        bars = ax1.bar(mut_types, counts, color='skyblue', edgecolor='navy', alpha=0.7)
        ax1.set_xlabel('Mutation Type')
        ax1.set_ylabel('Count')
        ax1.set_title('Mutation Spectrum')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                    str(count), ha='center', va='bottom')
        
        # Transition vs Transversion pie chart
        transitions = ['A>G', 'G>A', 'C>T', 'T>C']
        ti_count = sum(substitutions.get(t, 0) for t in transitions)
        tv_count = sum(counts) - ti_count
        
        if ti_count + tv_count > 0:
            ax2.pie([ti_count, tv_count], labels=['Transitions', 'Transversions'], 
                   autopct='%1.1f%%', startangle=90, colors=['lightcoral', 'lightblue'])
            ax2.set_title('Transitions vs Transversions')
        
        plt.tight_layout()
        return fig
    
    def plot_gene_expression_heatmap(self, expression_data: pd.DataFrame, 
                                   top_genes: int = 50, 
                                   cluster_samples: bool = True) -> plt.Figure:
        """Create heatmap of gene expression data."""
        # Select top variable genes if data is large
        if expression_data.shape[1] > top_genes:
            gene_var = expression_data.var(axis=0)
            top_var_genes = gene_var.nlargest(top_genes).index
            plot_data = expression_data[top_var_genes]
        else:
            plot_data = expression_data
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create heatmap
        sns.heatmap(plot_data.T, 
                   cmap='RdBu_r', 
                   center=0,
                   xticklabels=True if plot_data.shape[0] <= 20 else False,
                   yticklabels=True if plot_data.shape[1] <= 50 else False,
                   cbar_kws={'label': 'Expression Level'},
                   ax=ax)
        
        ax.set_xlabel('Samples')
        ax.set_ylabel('Genes')
        ax.set_title('Gene Expression Heatmap')
        
        plt.tight_layout()
        return fig


class NetworkVisualizer:
    """Visualize gene networks and brain connectivity."""
    
    def __init__(self):
        pass
    
    def plot_gene_network(self, correlation_matrix: pd.DataFrame, 
                         threshold: float = 0.5, 
                         max_nodes: int = 50) -> plt.Figure:
        """Plot gene co-expression network."""
        # Limit number of nodes for visualization
        if correlation_matrix.shape[0] > max_nodes:
            # Select most connected genes
            connections = (np.abs(correlation_matrix) > threshold).sum(axis=1)
            top_genes = connections.nlargest(max_nodes).index
            correlation_matrix = correlation_matrix.loc[top_genes, top_genes]
        
        # Create network graph
        G = nx.Graph()
        
        # Add nodes
        for gene in correlation_matrix.index:
            G.add_node(gene)
        
        # Add edges above threshold
        for i, gene1 in enumerate(correlation_matrix.index):
            for j, gene2 in enumerate(correlation_matrix.columns):
                if i < j:  # Avoid duplicate edges
                    corr = correlation_matrix.loc[gene1, gene2]
                    if abs(corr) > threshold:
                        G.add_edge(gene1, gene2, weight=abs(corr), correlation=corr)
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Calculate layout
        pos = nx.spring_layout(G, k=1, iterations=50)
        
        # Draw edges
        edges = G.edges(data=True)
        edge_colors = ['red' if d['correlation'] < 0 else 'blue' for u, v, d in edges]
        edge_widths = [d['weight'] * 3 for u, v, d in edges]
        
        nx.draw_networkx_edges(G, pos, edge_color=edge_colors, 
                              width=edge_widths, alpha=0.6, ax=ax)
        
        # Draw nodes
        node_sizes = [G.degree(node) * 50 + 100 for node in G.nodes()]
        nx.draw_networkx_nodes(G, pos, node_size=node_sizes, 
                              node_color='lightgreen', alpha=0.8, ax=ax)
        
        # Draw labels (only for small networks)
        if len(G.nodes()) <= 20:
            nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
        
        ax.set_title(f'Gene Co-expression Network (threshold: {threshold})')
        ax.axis('off')
        
        # Add legend
        red_line = plt.Line2D([0], [0], color='red', linewidth=3, label='Negative correlation')
        blue_line = plt.Line2D([0], [0], color='blue', linewidth=3, label='Positive correlation')
        ax.legend(handles=[red_line, blue_line], loc='upper right')
        
        plt.tight_layout()
        return fig
    
    def plot_brain_connectivity(self, connectivity_matrix: np.ndarray, 
                              region_names: List[str] = None,
                              threshold: float = 0.3) -> plt.Figure:
        """Plot brain connectivity as a circular network."""
        if region_names is None:
            region_names = [f"Region_{i+1}" for i in range(connectivity_matrix.shape[0])]
        
        # Create network
        G = nx.Graph()
        
        # Add nodes
        for i, region in enumerate(region_names):
            G.add_node(region, id=i)
        
        # Add edges above threshold
        for i in range(len(region_names)):
            for j in range(i+1, len(region_names)):
                conn_strength = abs(connectivity_matrix[i, j])
                if conn_strength > threshold:
                    G.add_edge(region_names[i], region_names[j], 
                             weight=conn_strength, 
                             original_weight=connectivity_matrix[i, j])
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 12))
        
        # Circular layout
        pos = nx.circular_layout(G)
        
        # Draw edges
        edges = G.edges(data=True)
        edge_colors = ['red' if d['original_weight'] < 0 else 'blue' for u, v, d in edges]
        edge_widths = [d['weight'] * 5 for u, v, d in edges]
        
        nx.draw_networkx_edges(G, pos, edge_color=edge_colors, 
                              width=edge_widths, alpha=0.7, ax=ax)
        
        # Draw nodes
        nx.draw_networkx_nodes(G, pos, node_size=1000, 
                              node_color='lightcoral', alpha=0.8, ax=ax)
        
        # Draw labels
        nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold', ax=ax)
        
        ax.set_title('Brain Connectivity Network')
        ax.axis('off')
        
        plt.tight_layout()
        return fig


class NeuralVisualizer:
    """Visualize neural signals and brain activity."""
    
    def __init__(self):
        pass
    
    def plot_eeg_signals(self, eeg_data: np.ndarray, 
                        channel_names: List[str] = None,
                        sampling_rate: int = 1000,
                        duration: float = 5.0) -> plt.Figure:
        """Plot EEG signals from multiple channels."""
        n_channels, n_samples = eeg_data.shape
        
        if channel_names is None:
            channel_names = [f"CH{i+1}" for i in range(n_channels)]
        
        # Limit duration for visualization
        samples_to_plot = int(min(duration * sampling_rate, n_samples))
        time = np.linspace(0, samples_to_plot / sampling_rate, samples_to_plot)
        
        fig, axes = plt.subplots(n_channels, 1, figsize=(15, 2*n_channels), sharex=True)
        
        if n_channels == 1:
            axes = [axes]
        
        for i in range(n_channels):
            signal = eeg_data[i, :samples_to_plot]
            axes[i].plot(time, signal, color='blue', linewidth=0.8)
            axes[i].set_ylabel(channel_names[i])
            axes[i].grid(True, alpha=0.3)
            
            # Set y-axis limits based on signal range
            y_range = np.ptp(signal)
            y_center = np.mean(signal)
            axes[i].set_ylim(y_center - y_range*0.6, y_center + y_range*0.6)
        
        axes[-1].set_xlabel('Time (s)')
        plt.suptitle('EEG Signals')
        plt.tight_layout()
        return fig
    
    def plot_frequency_spectrum(self, signal: np.ndarray, 
                               sampling_rate: int = 1000,
                               max_freq: float = 50.0) -> plt.Figure:
        """Plot frequency spectrum of neural signal."""
        # Compute FFT
        fft = np.fft.fft(signal)
        freqs = np.fft.fftfreq(len(signal), 1/sampling_rate)
        power = np.abs(fft)**2
        
        # Keep positive frequencies up to max_freq
        pos_mask = (freqs >= 0) & (freqs <= max_freq)
        freqs = freqs[pos_mask]
        power = power[pos_mask]
        
        # Create plot
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Power spectrum
        ax1.plot(freqs, power, color='blue', linewidth=1)
        ax1.set_xlabel('Frequency (Hz)')
        ax1.set_ylabel('Power')
        ax1.set_title('Power Spectrum')
        ax1.grid(True, alpha=0.3)
        
        # Frequency bands
        bands = {
            'Delta': (1, 4, 'red'),
            'Theta': (4, 8, 'orange'),
            'Alpha': (8, 13, 'green'),
            'Beta': (13, 30, 'blue'),
            'Gamma': (30, 50, 'purple')
        }
        
        band_powers = []
        band_names = []
        
        for band_name, (low_freq, high_freq, color) in bands.items():
            if high_freq <= max_freq:
                band_mask = (freqs >= low_freq) & (freqs <= high_freq)
                band_power = np.sum(power[band_mask])
                band_powers.append(band_power)
                band_names.append(band_name)
                
                # Highlight band in spectrum
                ax1.fill_between(freqs[band_mask], power[band_mask], 
                               alpha=0.3, color=color, label=band_name)
        
        ax1.legend()
        
        # Band power bar plot
        bars = ax2.bar(band_names, band_powers, 
                      color=[bands[name][2] for name in band_names], alpha=0.7)
        ax2.set_ylabel('Band Power')
        ax2.set_title('Frequency Band Powers')
        
        # Add value labels on bars
        for bar, power in zip(bars, band_powers):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(band_powers)*0.01,
                    f'{power:.0f}', ha='center', va='bottom')
        
        plt.tight_layout()
        return fig
    
    def plot_brain_topology(self, values: np.ndarray, 
                           positions: np.ndarray = None,
                           title: str = "Brain Topography") -> plt.Figure:
        """Plot brain topography map."""
        if positions is None:
            # Create default electrode positions (simplified)
            n_channels = len(values)
            angles = np.linspace(0, 2*np.pi, n_channels, endpoint=False)
            positions = np.column_stack([np.cos(angles), np.sin(angles)])
        
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Create interpolated topography
        from scipy.interpolate import griddata
        
        # Create grid for interpolation
        xi = np.linspace(-1.2, 1.2, 100)
        yi = np.linspace(-1.2, 1.2, 100)
        xi, yi = np.meshgrid(xi, yi)
        
        # Interpolate values
        zi = griddata(positions, values, (xi, yi), method='cubic')
        
        # Create head outline
        head_circle = plt.Circle((0, 0), 1, fill=False, linewidth=3, color='black')
        ax.add_patch(head_circle)
        
        # Plot topography
        contour = ax.contourf(xi, yi, zi, levels=20, cmap='RdBu_r', extend='both')
        plt.colorbar(contour, ax=ax, label='Amplitude')
        
        # Plot electrode positions
        ax.scatter(positions[:, 0], positions[:, 1], c='black', s=50, zorder=5)
        
        # Add electrode labels
        for i, (x, y) in enumerate(positions):
            ax.text(x, y+0.1, f'E{i+1}', ha='center', va='bottom', fontsize=8)
        
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(title)
        
        plt.tight_layout()
        return fig


def main():
    """Demonstrate visualization capabilities."""
    print("=== Visualization Demo ===")
    
    # Initialize visualizers
    genetic_viz = GeneticVisualizer()
    network_viz = NetworkVisualizer()
    neural_viz = NeuralVisualizer()
    
    # Test genetic visualizations
    print("\n1. Genetic Visualizations:")
    
    # DNA sequence visualization
    test_sequence = "ATGCGATCGTAGCATGCGATCGTAGCATGCGATCGTAGC"
    fig1 = genetic_viz.plot_dna_sequence(test_sequence)
    fig1.savefig('dna_sequence.png', dpi=150, bbox_inches='tight')
    print("Saved DNA sequence plot to 'dna_sequence.png'")
    
    # Generate synthetic expression data for heatmap
    np.random.seed(42)
    expression_data = pd.DataFrame(
        np.random.randn(20, 30),
        columns=[f"Gene_{i}" for i in range(30)],
        index=[f"Sample_{i}" for i in range(20)]
    )
    
    fig2 = genetic_viz.plot_gene_expression_heatmap(expression_data)
    fig2.savefig('expression_heatmap.png', dpi=150, bbox_inches='tight')
    print("Saved expression heatmap to 'expression_heatmap.png'")
    
    # Test network visualization
    print("\n2. Network Visualization:")
    
    # Generate synthetic correlation matrix
    n_genes = 20
    correlation_matrix = np.random.randn(n_genes, n_genes)
    correlation_matrix = correlation_matrix @ correlation_matrix.T  # Make positive semi-definite
    correlation_matrix = correlation_matrix / np.sqrt(np.diag(correlation_matrix)[:, None])
    correlation_matrix = correlation_matrix / np.sqrt(np.diag(correlation_matrix)[None, :])
    
    gene_names = [f"Gene_{i}" for i in range(n_genes)]
    correlation_df = pd.DataFrame(correlation_matrix, index=gene_names, columns=gene_names)
    
    fig3 = network_viz.plot_gene_network(correlation_df, threshold=0.5)
    fig3.savefig('gene_network.png', dpi=150, bbox_inches='tight')
    print("Saved gene network plot to 'gene_network.png'")
    
    # Test neural visualizations
    print("\n3. Neural Visualizations:")
    
    # Generate synthetic EEG data
    duration = 3.0
    sampling_rate = 1000
    n_samples = int(duration * sampling_rate)
    n_channels = 4
    time = np.linspace(0, duration, n_samples)
    
    # Create realistic EEG signals
    eeg_data = np.zeros((n_channels, n_samples))
    for ch in range(n_channels):
        # Add alpha rhythm (10 Hz)
        eeg_data[ch] += 2 * np.sin(2 * np.pi * 10 * time + np.random.uniform(0, 2*np.pi))
        # Add beta activity (20 Hz)
        eeg_data[ch] += 1 * np.sin(2 * np.pi * 20 * time + np.random.uniform(0, 2*np.pi))
        # Add noise
        eeg_data[ch] += 0.5 * np.random.randn(n_samples)
    
    fig4 = neural_viz.plot_eeg_signals(eeg_data, sampling_rate=sampling_rate, duration=2.0)
    fig4.savefig('eeg_signals.png', dpi=150, bbox_inches='tight')
    print("Saved EEG signals plot to 'eeg_signals.png'")
    
    # Frequency spectrum of first channel
    fig5 = neural_viz.plot_frequency_spectrum(eeg_data[0], sampling_rate=sampling_rate)
    fig5.savefig('frequency_spectrum.png', dpi=150, bbox_inches='tight')
    print("Saved frequency spectrum plot to 'frequency_spectrum.png'")
    
    # Close all figures to free memory
    plt.close('all')
    
    print("\n=== Visualization Demo Complete ===")
    print("All plots saved as PNG files in current directory")


if __name__ == "__main__":
    main()