#!/usr/bin/env python3
"""
Genetic Analysis Module for Computational Biology
Focuses on DNA sequence analysis, mutation detection, and gene expression modeling
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, r2_score
import random
from typing import List, Dict, Tuple, Optional
import re


class DNASequenceAnalyzer:
    """Analyze DNA sequences for patterns, mutations, and regulatory elements."""
    
    def __init__(self):
        self.nucleotides = ['A', 'T', 'G', 'C']
        self.codon_table = {
            'TTT': 'F', 'TTC': 'F', 'TTA': 'L', 'TTG': 'L',
            'TCT': 'S', 'TCC': 'S', 'TCA': 'S', 'TCG': 'S',
            'TAT': 'Y', 'TAC': 'Y', 'TAA': '*', 'TAG': '*',
            'TGT': 'C', 'TGC': 'C', 'TGA': '*', 'TGG': 'W',
            # ... (simplified codon table)
        }
        
    def generate_synthetic_dna(self, length: int, gc_content: float = 0.5) -> str:
        """Generate synthetic DNA sequence with specified GC content."""
        gc_count = int(length * gc_content / 2)
        at_count = int(length * (1 - gc_content) / 2)
        
        sequence = ['G'] * gc_count + ['C'] * gc_count + ['A'] * at_count + ['T'] * at_count
        sequence += random.choices(self.nucleotides, k=length - len(sequence))
        random.shuffle(sequence)
        return ''.join(sequence)
    
    def calculate_gc_content(self, sequence: str) -> float:
        """Calculate GC content of DNA sequence."""
        gc_count = sequence.count('G') + sequence.count('C')
        return gc_count / len(sequence) if sequence else 0.0
    
    def find_motifs(self, sequence: str, motif: str) -> List[int]:
        """Find all occurrences of a motif in the sequence."""
        positions = []
        start = 0
        while True:
            pos = sequence.find(motif, start)
            if pos == -1:
                break
            positions.append(pos)
            start = pos + 1
        return positions
    
    def translate_to_protein(self, dna_sequence: str) -> str:
        """Translate DNA sequence to protein sequence."""
        protein = []
        for i in range(0, len(dna_sequence) - 2, 3):
            codon = dna_sequence[i:i+3]
            amino_acid = self.codon_table.get(codon, 'X')
            if amino_acid == '*':  # Stop codon
                break
            protein.append(amino_acid)
        return ''.join(protein)
    
    def detect_mutations(self, reference: str, sample: str) -> List[Dict]:
        """Detect point mutations between reference and sample sequences."""
        mutations = []
        min_len = min(len(reference), len(sample))
        
        for i in range(min_len):
            if reference[i] != sample[i]:
                mutations.append({
                    'position': i,
                    'reference': reference[i],
                    'variant': sample[i],
                    'type': 'substitution'
                })
        
        return mutations


class GeneExpressionAnalyzer:
    """Analyze gene expression patterns and predict regulatory relationships."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.expression_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.regression_model = LinearRegression()
        
    def generate_expression_data(self, n_genes: int = 1000, n_samples: int = 100) -> pd.DataFrame:
        """Generate synthetic gene expression data."""
        # Create realistic gene expression patterns
        baseline_expression = np.random.lognormal(mean=2, sigma=1, size=(n_samples, n_genes))
        
        # Add some correlated gene groups (pathways)
        n_pathways = 10
        pathway_size = n_genes // n_pathways
        
        for i in range(n_pathways):
            start_idx = i * pathway_size
            end_idx = min((i + 1) * pathway_size, n_genes)
            
            # Add pathway-specific noise
            pathway_effect = np.random.normal(0, 0.5, n_samples).reshape(-1, 1)
            baseline_expression[:, start_idx:end_idx] += pathway_effect
        
        gene_names = [f"GENE_{i:04d}" for i in range(n_genes)]
        sample_names = [f"SAMPLE_{i:03d}" for i in range(n_samples)]
        
        return pd.DataFrame(baseline_expression, 
                          index=sample_names, 
                          columns=gene_names)
    
    def identify_differentially_expressed_genes(self, 
                                               expression_data: pd.DataFrame,
                                               condition1_samples: List[str],
                                               condition2_samples: List[str],
                                               threshold: float = 2.0) -> pd.DataFrame:
        """Identify differentially expressed genes between two conditions."""
        condition1_data = expression_data.loc[condition1_samples]
        condition2_data = expression_data.loc[condition2_samples]
        
        # Calculate fold change and p-values (simplified)
        mean1 = condition1_data.mean()
        mean2 = condition2_data.mean()
        
        fold_change = mean2 / mean1
        log2_fold_change = np.log2(fold_change)
        
        # Simple statistical test (in practice, use proper statistical tests)
        p_values = np.random.uniform(0, 1, len(expression_data.columns))
        
        results = pd.DataFrame({
            'gene': expression_data.columns,
            'mean_condition1': mean1,
            'mean_condition2': mean2,
            'fold_change': fold_change,
            'log2_fold_change': log2_fold_change,
            'p_value': p_values
        })
        
        # Filter by significance
        significant = (np.abs(results['log2_fold_change']) > np.log2(threshold)) & (results['p_value'] < 0.05)
        return results[significant].sort_values('p_value')
    
    def cluster_gene_expression(self, expression_data: pd.DataFrame, n_clusters: int = 5) -> Dict:
        """Cluster genes based on expression patterns."""
        # Scale the data
        scaled_data = self.scaler.fit_transform(expression_data.T)  # Transpose to cluster genes
        
        # Perform clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(scaled_data)
        
        # Organize results
        clusters = {}
        for i, gene in enumerate(expression_data.columns):
            cluster_id = cluster_labels[i]
            if cluster_id not in clusters:
                clusters[cluster_id] = []
            clusters[cluster_id].append(gene)
        
        return {
            'clusters': clusters,
            'cluster_centers': kmeans.cluster_centers_,
            'labels': cluster_labels
        }


class BrainGeneNetworkAnalyzer:
    """Analyze gene networks specifically related to brain development and function."""
    
    def __init__(self):
        self.brain_gene_categories = {
            'neurotransmitter': ['GABA', 'GLUT', 'DOPA', 'SERO', 'ACHE'],
            'ion_channels': ['SCN', 'KCNQ', 'CACN', 'GRIN', 'GABR'],
            'transcription_factors': ['FOXP2', 'TBR1', 'SATB2', 'BCL11B', 'FEZF2'],
            'synaptic': ['SHANK', 'NLGN', 'NRXN', 'DLG', 'GRIP'],
            'neurodevelopment': ['NEUROD', 'NEUROG', 'ASCL1', 'OLIG2', 'NKX']
        }
        
    def generate_brain_gene_network(self, n_genes_per_category: int = 20) -> pd.DataFrame:
        """Generate a synthetic brain gene co-expression network."""
        all_genes = []
        gene_categories = []
        
        for category, prefixes in self.brain_gene_categories.items():
            for prefix in prefixes:
                for i in range(n_genes_per_category // len(prefixes)):
                    gene_name = f"{prefix}{i+1}"
                    all_genes.append(gene_name)
                    gene_categories.append(category)
        
        n_genes = len(all_genes)
        
        # Create correlation matrix with category-based structure
        correlation_matrix = np.eye(n_genes)
        
        for i in range(n_genes):
            for j in range(i+1, n_genes):
                if gene_categories[i] == gene_categories[j]:
                    # Higher correlation within same category
                    correlation_matrix[i, j] = np.random.uniform(0.3, 0.8)
                else:
                    # Lower correlation between categories
                    correlation_matrix[i, j] = np.random.uniform(-0.2, 0.3)
                
                correlation_matrix[j, i] = correlation_matrix[i, j]
        
        return pd.DataFrame(correlation_matrix, 
                          index=all_genes, 
                          columns=all_genes)
    
    def identify_hub_genes(self, correlation_matrix: pd.DataFrame, threshold: float = 0.5) -> List[str]:
        """Identify hub genes (highly connected nodes) in the network."""
        # Count connections above threshold for each gene
        connections = (np.abs(correlation_matrix) > threshold).sum(axis=1) - 1  # Subtract self-connection
        
        # Sort by number of connections
        hub_genes = connections.sort_values(ascending=False)
        
        return hub_genes.head(10).index.tolist()
    
    def simulate_gene_knockout(self, 
                             correlation_matrix: pd.DataFrame, 
                             knockout_gene: str, 
                             effect_strength: float = 0.8) -> pd.DataFrame:
        """Simulate the effect of gene knockout on the network."""
        modified_matrix = correlation_matrix.copy()
        
        if knockout_gene in correlation_matrix.index:
            # Reduce correlations involving the knockout gene
            gene_idx = correlation_matrix.index.get_loc(knockout_gene)
            modified_matrix.iloc[gene_idx, :] *= (1 - effect_strength)
            modified_matrix.iloc[:, gene_idx] *= (1 - effect_strength)
            modified_matrix.iloc[gene_idx, gene_idx] = 1.0  # Keep diagonal as 1
        
        return modified_matrix


def main():
    """Demonstrate genetic analysis capabilities."""
    print("=== Genetic Analysis Demo ===")
    
    # Initialize analyzers
    dna_analyzer = DNASequenceAnalyzer()
    expression_analyzer = GeneExpressionAnalyzer()
    brain_analyzer = BrainGeneNetworkAnalyzer()
    
    # DNA Sequence Analysis
    print("\n1. DNA Sequence Analysis:")
    sample_dna = dna_analyzer.generate_synthetic_dna(300)
    print(f"Generated DNA sequence (first 60 bp): {sample_dna[:60]}...")
    print(f"GC Content: {dna_analyzer.calculate_gc_content(sample_dna):.3f}")
    
    # Find regulatory motifs
    tata_box = "TATAAA"
    motif_positions = dna_analyzer.find_motifs(sample_dna, tata_box)
    print(f"TATA box motifs found at positions: {motif_positions}")
    
    # Gene Expression Analysis
    print("\n2. Gene Expression Analysis:")
    expression_data = expression_analyzer.generate_expression_data(n_genes=100, n_samples=20)
    print(f"Generated expression data shape: {expression_data.shape}")
    
    # Simulate differential expression
    condition1_samples = [f"SAMPLE_{i:03d}" for i in range(10)]
    condition2_samples = [f"SAMPLE_{i:03d}" for i in range(10, 20)]
    
    deg_results = expression_analyzer.identify_differentially_expressed_genes(
        expression_data, condition1_samples, condition2_samples
    )
    print(f"Found {len(deg_results)} differentially expressed genes")
    
    # Brain Gene Network Analysis
    print("\n3. Brain Gene Network Analysis:")
    brain_network = brain_analyzer.generate_brain_gene_network(n_genes_per_category=10)
    print(f"Brain gene network shape: {brain_network.shape}")
    
    hub_genes = brain_analyzer.identify_hub_genes(brain_network)
    print(f"Top hub genes: {hub_genes[:5]}")
    
    # Simulate knockout
    if hub_genes:
        knockout_network = brain_analyzer.simulate_gene_knockout(brain_network, hub_genes[0])
        print(f"Simulated knockout of {hub_genes[0]}")
    
    print("\n=== Analysis Complete ===")


if __name__ == "__main__":
    main()